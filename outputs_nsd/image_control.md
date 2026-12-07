# Stimulus (image-feature) control

8 subjects. AlexNet conv5+fc6 features (PCA 1000, fit on training images). Each area residualized on the image features (ridge, out-of-fold on training images); then ridge vs RBF kernel ridge on the residuals.

| Target | Image-only r | V1-only r | Image+V1 r | Gain after image removed | Subjects > 0 | Sign-flip p |
|---|---|---|---|---|---|---|
| V1→V2 | 0.372 | 0.822 | 0.811 | +0.0006 | 8/8 | 0.0078 |
| V1→V3 | 0.348 | 0.754 | 0.754 | +0.0011 | 8/8 | 0.0078 |
| V1→hV4 | 0.352 | 0.657 | 0.683 | +0.0021 | 8/8 | 0.0078 |
