# 34b diagnostic (not part of the pipeline): why the 34a samples of b0 in the pilot cur medtrend sev_fire fit sit 4.9
# Monte Carlo se from the posterior mean (34b check (2)). Refits that model exactly as 34a (lines below are 34a's up to
# the fit) and prints, per fixed effect: the summary mean, the mean of the Gaussian approximation (configs), the
# improved mean (configs), and the means of N new samples (seed SEED) with use.improved.mean TRUE / FALSE.
# Usage: Rscript 34b_diag_b0.R pilot sev_fire medtrend cur 200 N SEED
# Output: D:/download/CoaR/out/34b_diag_b0_<N>_<SEED>.txt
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
cf <- fit$misc$configs
k <- which(cf$contents$tag %in% rownames(fit$summary.fixed))
nm <- cf$contents$tag[k]; ix <- cf$contents$start[k]
cfg <- cf$config[[1]]
N <- as.integer(args[6]); SEED <- as.integer(args[7])
sm <- function(imp) { s <- inla.posterior.sample(N, fit, seed = SEED, num.threads = "1:1", skew.corr = FALSE,
                                                  use.improved.mean = imp)
  ln <- rownames(s[[1]]$latent); sapply(nm, function(v) mean(sapply(s, function(x) x$latent[match(paste0(v, ":1"), ln)]))) }
res <- data.frame(name = nm, summary_mean = fit$summary.fixed[nm, "mean"], summary_sd = fit$summary.fixed[nm, "sd"],
                  ga_mean = cfg$mean[ix], improved_mean = cfg$improved.mean[ix], n_configs = cf$nconfig,
                  smp_improved = sm(TRUE), smp_ga = sm(FALSE))
res$z_improved <- (res$smp_improved - res$summary_mean) / (res$summary_sd / sqrt(N))
res$z_ga <- (res$smp_ga - res$summary_mean) / (res$summary_sd / sqrt(N))
capture.output(print(res, digits = 5), file = file.path(out_dir, paste0("34b_diag_b0_", N, "_", SEED, ".txt")))
print(res, digits = 5)
