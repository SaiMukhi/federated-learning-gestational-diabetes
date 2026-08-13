# Dataset

This project uses the open-access PhysioNet dataset:

**Visceral adipose tissue measurements during pregnancy, version 1.0.0**

Source page:
https://physionet.org/content/maternal-visceral-adipose/1.0.0/

Direct CSV:
https://physionet.org/files/maternal-visceral-adipose/1.0.0/visceral_fat.csv

DOI:
https://doi.org/10.13026/p729-7p53

The dataset contains pregnancy-related measurements and a gestational diabetes mellitus (GDM) outcome. The public release contains 133 final records after loss to follow-up. Missing values are explicitly described on the source page.

The project uses only predictors available around the first 20 weeks of pregnancy and does **not** use delivery-time variables such as birth weight, type of delivery, or gestational age at birth as model features. This avoids target leakage.

The source page lists the file license as Open Data Commons Attribution License v1.0. Check the source page before redistribution because license terms can change.

For GitHub, the recommended approach is to keep the dataset out of the repository and let users download it themselves.
