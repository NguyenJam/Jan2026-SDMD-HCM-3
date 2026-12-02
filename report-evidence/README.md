# Pronunciation model comparison

The final report compares the trained LSTM with a spelling nearest-neighbour baseline. Both models are scored on the same 1,024 CMUdict spellings outside the original training and validation sets. The evaluator scores the IPA sequence before the speech demo applies dictionary corrections.

| Model | Exact match | IPA symbol error rate |
| --- | ---: | ---: |
| Spelling nearest neighbour | 2.44% (25/1,024) | 40.63% |
| LSTM encoder and decoder | 40.14% (411/1,024) | 23.94% |

`comparison.json` records the split counts, baseline tuning, scores and checkpoint SHA-256. `held_out_predictions.csv` contains the reference and both predictions for each test word. The pronunciations come from [CMUdict](https://github.com/cmusphinx/cmudict) via the `cmudict` 1.1.3 package.

The comparison used the saved local checkpoint trained with commit `9a869ec`. To reproduce the table, extract the comparison bundle that accompanies the report. It contains that exact checkpoint, its vocabulary, and the project snapshot. Run these commands from the extracted bundle with Python 3.14.

```bash
python -m pip install cmudict==1.1.3 keras==3.15.1 numpy==2.4.6 scikit-learn==1.9.0
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python evaluate_pronunciation.py project artifacts results
```

[Actions run #11](https://github.com/NguyenJam/Jan2026-SDMD-HCM-3/actions/runs/45796304384) is a separate training run. Its summary shows 96 incoming rows, successful DVC restore and push, 87.79% validation phone-token accuracy, and 45.70% exact pronunciation match on the validation sample. The run artifact includes the trained model, WAV, data quality and monitoring reports.

GenAI assistance was used to write and run `evaluate_pronunciation.py`.
