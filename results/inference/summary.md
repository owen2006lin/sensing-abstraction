# Inference timing

```
test set : 9914 targets, 25360 multipath components, 4567 drops, 10 runs after 1 warmup
detection model : models/extreme/full_classifier.joblib
position model : models/position_model.joblib
model load (one off) : 0.019 s
features   : mean 0.0405 s, std 0.0059 s, min 0.0322 s, max 0.0536 s
detection  : mean 0.0519 s, std 0.0024 s, min 0.0494 s, max 0.0569 s
error      : mean 0.3313 s, std 0.0131 s, min 0.3104 s, max 0.3484 s
total      : mean 0.4237 s, std 0.0178 s, min 0.4024 s, max 0.4507 s
per target : 42.7 us, per drop : 0.093 ms
```
