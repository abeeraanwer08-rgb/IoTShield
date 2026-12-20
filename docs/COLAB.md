# Testing IoTShield on Google Colab

1. On GitHub open the repository, press **Code → Download ZIP** (the repository is private, so a plain
   `git clone` in Colab would need a token; the ZIP does not).
2. Open <https://colab.research.google.com>, **File → Upload notebook**, choose
   `notebooks/IoTShield_Colab_Test.ipynb` from the same ZIP.
3. **Runtime → Run all.** Cell 1 asks for the ZIP; choose the file you downloaded in step 1.
4. When it finishes, copy the **REPORT BLOCK** printed by cell 3 and send it back, or download the results ZIP
   from cell 5 (tables for the report).

The notebook does not retrain. It loads the saved models, scores the 3,001 held-out flows
(`data/demo/holdout_traffic.csv`) and prints: learned parameters per model, accuracy of all six models,
per-class results and the confusion matrix, an explanation-arithmetic check, input validation, a noise test
and the IAT effect. Accuracy numbers are exact and must match the table at the top of the notebook; timings
depend on the Colab machine. The same script runs anywhere: `python scripts/colab_evaluate.py`.

What it cannot show: how the model behaves on another dataset or a different network. The held-out flows come
from the same recording as the training data (see `docs/AUDIT.md`).
