# 28b - The article's Cox model (CDR 105_cox_fit.R) for any region, with the data file and the output tag as
# arguments. Model, mesh, priors, covariates and outputs are those of 105_cox_fit.R, unchanged (lines marked
# "as 105"), so that every region gets the base hazard of the article and the pilot fit can be checked against
# the article's own fits (C:/Users/DELL/Desktop/MSD-data/analysis/out/wu/cox_<resp>_<last>_60_clim_*.csv).
#   frequency  y_it ~ b0 + [fwic + smc] + fwi + sm + f(year, iid) + f(u, SPDE)     (binomial, cloglog)
#   severity   s_it ~ b0 + [fwic + smc] + f(u, SPDE)                                (gamma, log link)
# The "rep" option and the whp/lf covariates of 105 are not carried: whp and lf are US-only (WHP 2023, LANDFIRE).
# Usage: Rscript 28b_cox_fit_region.R <region> <response> <last_train_year> <covs none|clim>
# Output: D:/download/CoaR/out/coxr_<region>_<response>_<last>_60_<covs>_fixed.csv, _u.csv, _year.csv
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
region <- args[1]; resp <- args[2]; last <- as.numeric(args[3]); covs <- args[4]
stopifnot(covs %in% c("none", "clim"))
max_edge <- 60                                                                                    # as 105 (main)
out_dir <- "D:/download/CoaR/out"
tag <- file.path(out_dir, paste0("coxr_", region, "_", resp, "_", last, "_", max_edge, "_", covs))
d <- read.csv(file.path(out_dir, paste0("cox_", region, ".csv")))
cl <- read.csv(file.path(out_dir, paste0("cox_", region, "_cells.csv")))
d <- d[d$year <= last, ]                                                                          # as 105
sev <- grepl("^sev_", resp)
if (sev) d <- d[is.finite(d[[resp]]), ]
loc <- as.matrix(cl[, c("x_km", "y_km")])
mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(max_edge, 3 * max_edge), cutoff = max_edge / 4, offset = c(50, 300))  # as 105
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(50, 0.5), prior.sigma = c(1, 0.5))  # as 105
yr <- d$year - 2000
idx_u <- inla.spde.make.index("u", n.spde = spde$n.spde)
A_u <- inla.spde.make.A(mesh, loc = loc[d$cell, ])
y <- d[[resp]]
st <- switch(covs, none = character(0), clim = c("fwic", "smc"))                                 # as 105
eff <- data.frame(b0 = rep(1, nrow(d)))
for (v in st) eff[[v]] <- d[[v]]
if (!sev) { eff$fwi <- d$fwi; eff$sm <- d$sm; eff$year <- yr }
stk <- inla.stack(data = list(y = y), A = list(A_u, 1), effects = list(idx_u, eff), tag = "est")
rhs <- paste(c("-1", "b0", st), collapse = " + ")
if (sev) {
  f <- as.formula(paste("y ~", rhs, "+ f(u, model = spde)"))
  fam <- "gamma"; cf <- list()
} else {
  f <- as.formula(paste("y ~", rhs, "+ fwi + sm + f(year, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))) + f(u, model = spde)"))
  fam <- "binomial"; cf <- list(link = "cloglog")
}
t0 <- Sys.time()
fit <- inla(f, family = fam, control.family = cf, data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)),
            control.inla = list(int.strategy = "eb"), control.compute = list(config = FALSE, mlik = TRUE),
            num.threads = "8:1", verbose = FALSE)                                                  # as 105
cat(region, resp, last, max_edge, covs, "fit time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2), " mesh:", mesh$n, "\n")
hp <- fit$summary.hyperpar
out <- data.frame(name = c(rownames(fit$summary.fixed), rownames(hp), "mlik", "n"),
                  mean = c(fit$summary.fixed$mean, hp$mean, fit$mlik[1, 1], nrow(d)),
                  q025 = c(fit$summary.fixed$`0.025quant`, hp$`0.025quant`, NA, NA),
                  q975 = c(fit$summary.fixed$`0.975quant`, hp$`0.975quant`, NA, NA))
write.csv(out, paste0(tag, "_fixed.csv"), row.names = FALSE)
proj <- inla.spde.make.A(mesh, loc = loc)
write.csv(data.frame(cell = cl$cell, u = as.vector(proj %*% fit$summary.random$u$mean)), paste0(tag, "_u.csv"), row.names = FALSE)
if (!sev) write.csv(data.frame(year = fit$summary.random$year$ID + 2000, y = fit$summary.random$year$mean), paste0(tag, "_year.csv"), row.names = FALSE)
cat("DONE\n")
