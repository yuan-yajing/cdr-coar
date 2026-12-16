# 30a - M1 'mediated' and 'medtrend' for any region: the specifications of the article's century CoaR (09) and
# retrospective test, 04c_m1_fit.R / 09_fit.R with the region, the temperature convention and the output tag as
# arguments. Built on 26c (same mesh, priors, year effect, outputs); the only change is the covariate set, copied from
# 04c:31 and 09_fit.R:33-35 (lines marked "as 04c" / "as 09_fit").
#   mediated  temperature terms + fwic + smc (+ fwi + sm for frequency)
#   medtrend  mediated + trend = (year - 2011.5) / 10
# Covariates fwic/smc/fwi/sm: for the pilot from r_pilot.csv (the article's m1_pacific.csv columns, kept by 26b); for
# the other regions from out/cox_<region>.csv (28a: the article's definitions, soil moisture over the region's fire
# season), joined on cell and year.
# Usage: Rscript 30a_m1_mediated_region.R <region> <response> <spec mediated|medtrend> <conv cur|lag> [last]
# Output: D:/download/CoaR/out/m1r_<region>_<conv>_<response>_<spec>[_<last>]_fixed.csv, _u.csv, _year.csv
lib <- Sys.getenv("R_LIBS_USER"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(INLA); library(fmesher)})
args <- commandArgs(trailingOnly = TRUE)
region <- args[1]; resp <- args[2]; spec <- args[3]; conv <- args[4]
stopifnot(spec %in% c("mediated", "medtrend"), conv %in% c("cur", "lag"))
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
