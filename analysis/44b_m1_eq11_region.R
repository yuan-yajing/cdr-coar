# 44b - 35a_m1_eq11_lag.R (unchanged otherwise) for the two other fire regions: D is the booking-weighted SPEI-12 of
# 44b_region_drought.py prepare (out/44b_spei_lag_<region>.csv). Only the region check and the SPEI file differ.
# Usage: Rscript 44b_m1_eq11_region.R <se_australia|mediterranean> <response ev_fire|sev_fire> eq11 lag
# 35a's header follows.
# 35a - 34c_m1_eq11.R for the convention lag (the article's convention since 2026-12-14): D is the booking-weighted
# SPEI-12 of September (35a_drought_lag.py prepare), as treg_lag weights the fire seasons (26b). 34c's header follows.
# 34c - M1 with the drought term of the plan's Eq. (11): lambda = lambda0 exp(beta_T dT + beta_D dD), D the SPEI-12
# of September (34c_prepare.py). Copy of 30a_m1_mediated_region.R (same mesh, priors, year effect, outputs); the only
# change is the covariate set:
#   eq11  temperature terms + fwic + smc + D, in frequency and in severity (D in both parts, as Eq. 11 puts it in the
#         whole intensity); fwi and sm are left out, so the temperature terms carry what temperature does through
#         fire weather (as the 'total' fit) and D carries the drought index
# Pilot and convention lag only.
# Usage: Rscript 35a_m1_eq11_lag.R pilot <response ev_fire|sev_fire> eq11 lag
# Output: D:/download/CoaR/out/m1r_pilot_lag_<response>_eq11_fixed.csv, _u.csv, _year.csv
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
region <- args[1]; resp <- args[2]; spec <- args[3]; conv <- args[4]
stopifnot(region %in% c("se_australia", "mediterranean"), spec == "eq11", conv == "lag")
last <- if (length(args) >= 5) as.numeric(args[5]) else 2022
# years to drop: one year, or several joined by "_" (e.g. 2019_2020, the Black Summer split over two GFC years)
drop <- if (length(args) >= 6) as.numeric(strsplit(args[6], "_")[[1]]) else numeric(0)
out_dir <- "D:/download/CoaR/out"
tag <- file.path(out_dir, paste0("m1r_", region, "_", conv, "_", resp, "_", spec, if (last != 2022) paste0("_", last) else "",
                                 if (length(drop) > 0) paste0("_drop", paste(drop, collapse = "_")) else ""))
d <- read.csv(file.path(out_dir, paste0("r_", region, ".csv")))
for (v in c("treg", "treg1", "tloc", "tclim")) d[[v]] <- d[[paste0(v, "_", conv)]]
cov <- c("fwic", "smc", "fwi", "sm")
if (!all(cov %in% names(d))) {
  cx <- read.csv(file.path(out_dir, paste0("cox_", region, ".csv")))[, c("cell", "year", cov)]
  n0 <- nrow(d); d <- merge(d, cx, by = c("cell", "year")); stopifnot(nrow(d) == n0)
  d <- d[order(d$year, d$cell), ]
}
d <- d[d$year <= last & !(d$year %in% drop), ]
sp <- read.csv(file.path(out_dir, paste0("44b_spei_lag_", region, ".csv")))                    # 44b prepare
n0 <- nrow(d); d <- merge(d, sp, by = c("cell", "year")); stopifnot(nrow(d) == n0, all(is.finite(d$spei)))
d <- d[order(d$year, d$cell), ]
cl <- read.csv(file.path(out_dir, paste0("r_", region, "_cells.csv")))
sev <- grepl("^sev_", resp)
if (sev) d <- d[is.finite(d[[resp]]), ]
max_edge <- 60                                                                                   # as 04c
loc <- as.matrix(cl[, c("x_km", "y_km")])
mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(max_edge, 3 * max_edge), cutoff = max_edge / 4, offset = c(50, 300))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(50, 0.5), prior.sigma = c(1, 0.5))  # as 04c
idx_u <- inla.spde.make.index("u", n.spde = spde$n.spde)
A_u <- inla.spde.make.A(mesh, loc = loc[d$cell, ])
tv <- c("tclim", "treg", "tloc", if (grepl("other", resp)) "treg1")                              # as 04c
mv <- c("fwic", "smc", "spei")                                                                    # Eq. 11
eff <- data.frame(b0 = rep(1, nrow(d)))
for (v in c(tv, mv)) eff[[v]] <- d[[v]]
eff$year <- d$year - 2000
stk <- inla.stack(data = list(y = d[[resp]]), A = list(A_u, 1), effects = list(idx_u, eff), tag = "est")
rhs <- paste(c("-1", "b0", tv, mv), collapse = " + ")
f <- as.formula(paste("y ~", rhs, "+ f(year, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))) + f(u, model = spde)"))
if (sev) { fam <- "gamma"; cf <- list() } else { fam <- "binomial"; cf <- list(link = "cloglog") }    # as 04c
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
cat(region, conv, resp, spec, "fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), " mesh:", mesh$n, "n:", nrow(d), "\n")
