# F1 Pit-Stop Prediction: year-adjusted smoothed target encoding for Driver
# DriverEnc = sum(PitNextLap - year-group pit rate) / (n + m), with m = 50.
# Year-adjusted because a plain driver pit rate mostly repeats the 2023 anomaly.
#
# Usage in CV fold k (fit on training rows only, to avoid leakage):
#   tr$DriverEnc  <- oof_driver_encoding(tr)
#   val$DriverEnc <- apply_driver_encoder(fit_driver_encoder(tr), val)

DRIVER_SMOOTHING <- 50

fit_driver_encoder <- function(df, m = DRIVER_SMOOTHING) {
  is2023 <- df$Year == 2023
  yearRates <- c(other = mean(df$PitNextLap[!is2023]),
                 y2023 = mean(df$PitNextLap[is2023]))
  residual <- df$PitNextLap - ifelse(is2023, yearRates["y2023"], yearRates["other"])
  sums <- tapply(residual, df$Driver, sum)
  counts <- tapply(residual, df$Driver, length)
  list(enc = sums / (counts + m), m = m)
}

apply_driver_encoder <- function(encoder, newdata) {
  out <- unname(encoder$enc[newdata$Driver])
  out[is.na(out)] <- 0                      # unseen driver: no adjustment
  out
}

oof_driver_encoding <- function(df, m = DRIVER_SMOOTHING, k = 5, seed = 3220) {
  set.seed(seed)   # inner folds: no row sees its own label
  inner <- integer(nrow(df))
  for (cls in 0:1) {
    idx <- which(df$PitNextLap == cls)
    inner[idx] <- sample(rep(seq_len(k), length.out = length(idx)))
  }
  out <- numeric(nrow(df))
  for (j in seq_len(k)) {
    encoder <- fit_driver_encoder(df[inner != j, ], m)
    out[inner == j] <- apply_driver_encoder(encoder, df[inner == j, ])
  }
  out
}
