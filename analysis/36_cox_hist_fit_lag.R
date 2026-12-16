# 36 - 05b_cox_hist_fit.R under the fire-temperature convention lag (copy; 05b stays the cur version). Fire only:
# tclim, treg, tloc are replaced by the booking-weighted columns tclim_L, treg_L, tloc_L of
# out/m1_pacific_hist_lag.csv (36_estimators_lag.py prepare); data, mesh, priors and history terms as 05b.
# Output m1lag_<response>_<spec>[_last]_*.csv. Original header:
# 05b - INLA fits with disturbance history for the fair comparison with xgb_rich (05c).
# Same model as 04c_m1_fit.R 'mediated' (cloglog frequency / gamma severity, year iid + SPDE, same mesh and priors)
# plus the history covariates of 05b_hist_prepare.py (z = log10(1 + 1e4 h): previous-year loss, previous 3-year sum,
# cumulative loss since 2001; fire and other).
#   spec hist      mediated + history                            (comparable with xgb_rich)
#   spec histcell  hist + f(cell, iid)                           (cell frailty: the history coefficients then measure
#                                                                 within-cell dependence over time, not that burned
#                                                                 cells are fire-prone cells)
# Usage: Rscript 36_cox_hist_fit_lag.R <ev_fire|sev_fire> <spec> [last training year, default 2022]
# Output: D:/download/CoaR/out/m1lag_<response>_<spec>[_last]_{fixed,u,year}.csv
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
resp <- args[1]; spec <- args[2]
last <- if (length(args) >= 3) as.numeric(args[3]) else 2022
out_dir <- "D:/download/CoaR/out"
stopifnot(grepl("_fire$", resp))
tag <- file.path(out_dir, paste0("m1lag_", resp, "_", spec, if (last != 2022) paste0("_", last) else ""))
d <- read.csv(file.path(out_dir, "m1_pacific_hist_lag.csv"))
for (v in c("tclim", "treg", "tloc")) d[[v]] <- d[[paste0(v, "_L")]]
d <- d[d$year <= last, ]
cl <- read.csv(file.path(out_dir, "m1_cells.csv"))
sev <- grepl("^sev_", resp)
if (sev) d <- d[is.finite(d[[resp]]), ]
max_edge <- 60
loc <- as.matrix(cl[, c("x_km", "y_km")])
mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(max_edge, 3 * max_edge), cutoff = max_edge / 4, offset = c(50, 300))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(50, 0.5), prior.sigma = c(1, 0.5))
idx_u <- inla.spde.make.index("u", n.spde = spde$n.spde)
A_u <- inla.spde.make.A(mesh, loc = loc[d$cell, ])
tv <- c("tclim", "treg", "tloc", if (grepl("other", resp)) "treg1")
mv <- c("fwic", "smc", if (!sev) c("fwi", "sm"))
hv <- paste0("z", c("h1", "h3", "hc"), "_", rep(c("fire", "other"), each = 3))
eff <- data.frame(b0 = rep(1, nrow(d)))
for (v in c(tv, mv, hv)) eff[[v]] <- d[[v]]
eff$year <- d$year - 2000
eff$cell <- d$cell
stk <- inla.stack(data = list(y = d[[resp]]), A = list(A_u, 1), effects = list(idx_u, eff), tag = "est")
pc <- "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))"
rhs <- paste(c("-1", "b0", tv, mv, hv, paste0("f(year, model = 'iid', ", pc, ")"), "f(u, model = spde)",
               if (spec == "histcell") paste0("f(cell, model = 'iid', ", pc, ")")), collapse = " + ")
f <- as.formula(paste("y ~", rhs))
fam <- if (sev) "gamma" else "binomial"
cf <- if (sev) list() else list(link = "cloglog")
t0 <- Sys.time()
fit <- inla(f, family = fam, control.family = cf, data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)),
            control.inla = list(int.strategy = "eb"), control.compute = list(config = FALSE, mlik = TRUE),
            num.threads = "8:1", verbose = FALSE)
hp <- fit$summary.hyperpar
out <- data.frame(name = c(rownames(fit$summary.fixed), rownames(hp), "mlik", "n"),
                  mean = c(fit$summary.fixed$mean, hp$mean, fit$mlik[1, 1], nrow(d)),
                  sd = c(fit$summary.fixed$sd, hp$sd, NA, NA),
                  q025 = c(fit$summary.fixed$`0.025quant`, hp$`0.025quant`, NA, NA),
                  q975 = c(fit$summary.fixed$`0.975quant`, hp$`0.975quant`, NA, NA))
write.csv(out, paste0(tag, "_fixed.csv"), row.names = FALSE)
proj <- inla.spde.make.A(mesh, loc = loc)
write.csv(data.frame(cell = cl$cell, u = as.vector(proj %*% fit$summary.random$u$mean)), paste0(tag, "_u.csv"), row.names = FALSE)
write.csv(data.frame(year = fit$summary.random$year$ID + 2000, y = fit$summary.random$year$mean), paste0(tag, "_year.csv"), row.names = FALSE)
if (spec == "histcell")
  write.csv(data.frame(cell = fit$summary.random$cell$ID, v = fit$summary.random$cell$mean), paste0(tag, "_cell.csv"), row.names = FALSE)
cat(resp, spec, last, "fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), " n:", nrow(d), "\n")
