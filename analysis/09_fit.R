# 09 - Rolling INLA fits of the M1 model with a linear trend term (spec medtrend = 04c mediated + trend), for the
# time-varying temperature hazard of 09_warming_hazard.py. Copy of 04c_m1_fit.R (04c unchanged); only the spec differs:
#   medtrend  mediated covariates (fwic, smc [, fwi, sm]) + trend = (year - 2011.5) / 10 (per decade, all causes)
# Discrete-time Cox model (cloglog, the proportional-hazards model for annual intervals) and gamma severity model,
# INLA + SPDE, adapted from 105_cox_fit.R of the CDR analysis (same mesh settings, priors and year effect).
#   frequency  y_it ~ b0 + temperature terms [+ fwi + sm + fwic + smc] + f(year, iid) + f(u, SPDE)
#   severity   s_it ~ b0 + temperature terms + f(year, iid) + f(u, SPDE)     (event cell-years, gamma, log link)
# Temperature terms (04b): treg (regional interannual anomaly), tloc (within-year local anomaly), tclim (cell
# climatology contrast, space for time); treg1 (lag 1) for other disturbance.
# Usage: Rscript 04c_m1_fit.R <response> <spec> [last training year, default 2022]
#        response ev_fire|ev_other|sev_fire|sev_other,
#        spec total | mediated (+ FWI, soil moisture) | detrended (total + linear trend: treg from detrended years)
# Output: D:/download/CoaR/out/m1_<response>_<spec>_fixed.csv
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
resp <- args[1]; spec <- args[2]
last <- if (length(args) >= 3) as.numeric(args[3]) else 2022          # last training year
out_dir <- "D:/download/CoaR/out"
tag <- file.path(out_dir, paste0("m1_", resp, "_", spec, if (last != 2022) paste0("_", last) else ""))
d <- read.csv(file.path(out_dir, "m1_pacific.csv"))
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
mv <- if (spec %in% c("mediated", "medtrend")) c("fwic", "smc", if (!sev) c("fwi", "sm")) else character(0)
if (spec == "detrended") { d$trend <- (d$year - 2011.5) / 10; mv <- "trend" }   # linear trend per decade
if (spec == "medtrend") { d$trend <- (d$year - 2011.5) / 10; mv <- c(mv, "trend") }
eff <- data.frame(b0 = rep(1, nrow(d)))
for (v in c(tv, mv)) eff[[v]] <- d[[v]]
eff$year <- d$year - 2000
stk <- inla.stack(data = list(y = d[[resp]]), A = list(A_u, 1), effects = list(idx_u, eff), tag = "est")
rhs <- paste(c("-1", "b0", tv, mv), collapse = " + ")
if (sev) {
  # year iid effect also for severity: treg is constant within a year, so without it the year-level shocks are
  # treated as independent cell replicates (105_cox_fit.R has no year effect in the severity model)
  f <- as.formula(paste("y ~", rhs, "+ f(year, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))) + f(u, model = spde)"))
  fam <- "gamma"; cf <- list()
} else {
  f <- as.formula(paste("y ~", rhs, "+ f(year, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))) + f(u, model = spde)"))
  fam <- "binomial"; cf <- list(link = "cloglog")
}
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
cat(resp, spec, "fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), " mesh:", mesh$n, "n:", nrow(d), "\n")
