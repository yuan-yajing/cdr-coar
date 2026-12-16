# 34a - Joint posterior samples of the M1 fits behind the century CoaR (the plan's M5 asks that CoaR
# and CoES carry a stated estimation uncertainty). A copy of 30a_m1_mediated_region.R (nothing there is edited) with
# two changes: control.compute config = TRUE, and after the fit S joint samples of the latent field are drawn with
# inla.posterior.sample (seed 134, one thread, so the draws are reproducible). Saved per sample: the fixed effects,
# the year effects and the spatial field projected to the cells -- exactly the three pieces 09's replay() uses.
# The posterior means of this fit are also written, so 34b can check them against 30a's (INLA reproducibility).
# skew.corr = FALSE: the skewness correction needs the R package 'sn', which is not installed (first run stopped
# there); without it the samples come from the Gaussian approximation of the latent field at the posterior mode of
# the hyperparameters (int.strategy 'eb', as the fit), with INLA's improved mean.
# Usage: Rscript 34a_posterior_samples.R <region> <response> <spec mediated|medtrend> <conv cur|lag> [S = 200]
# Output: D:/download/CoaR/out/post/m1p_<region>_<conv>_<response>_<spec>_{fixed,u,year}.csv (posterior means, as 30a)
#         and _sfixed.csv (S x fixed), _syear.csv (S x years), _su.csv (S x cells)
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
region <- args[1]; resp <- args[2]; spec <- args[3]; conv <- args[4]
stopifnot(spec %in% c("mediated", "medtrend"), conv %in% c("cur", "lag"))
S <- if (length(args) >= 5) as.integer(args[5]) else 200L
last <- 2022
drop <- numeric(0)
out_dir <- "D:/download/CoaR/out"
tag <- file.path(out_dir, "post", paste0("m1p_", region, "_", conv, "_", resp, "_", spec))
d <- read.csv(file.path(out_dir, paste0("r_", region, ".csv")))
for (v in c("treg", "treg1", "tloc", "tclim")) d[[v]] <- d[[paste0(v, "_", conv)]]
cov <- c("fwic", "smc", "fwi", "sm")
if (!all(cov %in% names(d))) {
  cx <- read.csv(file.path(out_dir, paste0("cox_", region, ".csv")))[, c("cell", "year", cov)]
  n0 <- nrow(d); d <- merge(d, cx, by = c("cell", "year")); stopifnot(nrow(d) == n0)
  d <- d[order(d$year, d$cell), ]
}
d <- d[d$year <= last & !(d$year %in% drop), ]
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
mv <- c("fwic", "smc", if (!sev) c("fwi", "sm"))                                                  # as 04c / 09_fit
if (spec == "medtrend") { d$trend <- (d$year - 2011.5) / 10; mv <- c(mv, "trend") }               # as 09_fit
eff <- data.frame(b0 = rep(1, nrow(d)))
for (v in c(tv, mv)) eff[[v]] <- d[[v]]
eff$year <- d$year - 2000
stk <- inla.stack(data = list(y = d[[resp]]), A = list(A_u, 1), effects = list(idx_u, eff), tag = "est")
rhs <- paste(c("-1", "b0", tv, mv), collapse = " + ")
f <- as.formula(paste("y ~", rhs, "+ f(year, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)))) + f(u, model = spde)"))
if (sev) { fam <- "gamma"; cf <- list() } else { fam <- "binomial"; cf <- list(link = "cloglog") }    # as 04c
t0 <- Sys.time()
fit <- inla(f, family = fam, control.family = cf, data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)),
            control.inla = list(int.strategy = "eb"), control.compute = list(config = TRUE, mlik = TRUE),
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

# joint posterior samples: fixed effects, year effects, field at the cells
t1 <- Sys.time()
smp <- inla.posterior.sample(S, fit, seed = 134L, num.threads = "1:1", skew.corr = FALSE)
ln <- rownames(smp[[1]]$latent)
fx_names <- rownames(fit$summary.fixed)
i_fx <- match(paste0(fx_names, ":1"), ln)
i_yr <- grep("^year:", ln)
i_u <- grep("^u:", ln)
stopifnot(!anyNA(i_fx), length(i_yr) == nrow(fit$summary.random$year), length(i_u) == mesh$n)
SF <- t(sapply(smp, function(s) s$latent[i_fx, 1])); colnames(SF) <- fx_names
SY <- t(sapply(smp, function(s) s$latent[i_yr, 1])); colnames(SY) <- fit$summary.random$year$ID + 2000
SU <- t(sapply(smp, function(s) as.vector(proj %*% s$latent[i_u, 1]))); colnames(SU) <- cl$cell
write.csv(SF, paste0(tag, "_sfixed.csv"), row.names = FALSE)
write.csv(SY, paste0(tag, "_syear.csv"), row.names = FALSE)
write.csv(SU, paste0(tag, "_su.csv"), row.names = FALSE)
cat(region, conv, resp, spec, "samples:", S, "time (min):", round(as.numeric(difftime(Sys.time(), t1, units = "mins")), 2), "\n")
