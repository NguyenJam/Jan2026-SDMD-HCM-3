"""Compare the group checkpoint and a spelling nearest-neighbour baseline."""
import argparse
import ast
import csv
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

import cmudict
import keras
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def load_project_helpers(model_path):
    # Reuse the checked-in text functions without loading the speech synthesizer.
    constants = {"CMU_TO_IPA", "VOWELS", "MAX_WORD_LENGTH", "MAX_PHONE_LENGTH",
                 "DEMO_TRAIN_WORDS", "MAX_TRAIN_WORDS", "SEED"}
    functions = {"cmu_pronunciation_to_ipa", "histogram_bins", "load_training_pairs",
                 "encode_words", "greedy_decode"}
    tree = ast.parse(model_path.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in node.targets
        )) or (isinstance(node, ast.FunctionDef) and node.name in functions)
    ]
    scope = dict(globals(), DEFAULT_UPDATE_DATA=Path("data/prepared/new_data.csv"))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(model_path), "exec"), scope)
    return scope


def edit_distance(reference, prediction):
    current = list(range(len(prediction) + 1))
    for i, ref in enumerate(reference, 1):
        previous, current = current, [i]
        for j, token in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref != token)))
    return current[-1]


def score(references, predictions):
    exact = sum(ref == pred for ref, pred in zip(references, predictions))
    edits = sum(edit_distance(ref, pred) for ref, pred in zip(references, predictions))
    symbols = sum(map(len, references))
    return dict(words=len(references), exact_matches=exact, exact_accuracy=exact / len(references),
                symbol_edits=edits, reference_symbols=symbols, symbol_error_rate=edits / symbols)


def inference_layers(model):
    encoder = model.get_layer("encoder_lstm")
    encoder_input = keras.Input(shape=model.inputs[0].shape[1:], dtype="int32")
    _, h, c = encoder(model.get_layer("grapheme_embedding")(encoder_input))
    decoder = model.get_layer("decoder_lstm")
    token = keras.Input(shape=(1,), dtype="int32")
    last_h = keras.Input(shape=(encoder.units,))
    last_c = keras.Input(shape=(encoder.units,))
    out, h2, c2 = decoder(model.get_layer("phone_embedding")(token), initial_state=[last_h, last_c])
    logits = model.get_layer("phone_output")(out)
    return keras.Model(encoder_input, [h, c]), keras.Model([token, last_h, last_c], [logits, h2, c2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    helper = load_project_helpers(args.project / "model.py")
    # The checked-in batch passed validation. Load its normalized values with the project loader.
    updates = args.project / "data" / "new_data.csv"
    with updates.open(encoding="utf-8-sig", newline="") as file:
        update_words = {entry["word"].strip().lower() for entry in csv.DictReader(file)}
    pairs, data_summary = helper["load_training_pairs"](updates)
    required_words = update_words | helper["DEMO_TRAIN_WORDS"]
    required = [i for i, (word, _) in enumerate(pairs) if word in required_words]
    required_set = set(required)
    others = np.random.default_rng(helper["SEED"]).permutation(
        [i for i in range(len(pairs)) if i not in required_set])
    cut = len(pairs) // 10
    validation = [pairs[i] for i in others[:cut]]
    train = [pairs[i] for i in required + list(others[cut:])]
    fit_words, fit_targets = zip(*train)
    fit_targets = np.asarray(fit_targets)
    val_words, val_targets = zip(*validation[:1024])
    used = set(dict(pairs)) | required_words
    dictionary = cmudict.dict()
    test_pool = []
    eligible = alternatives = 0
    for word, pronunciations in sorted(dictionary.items()):
        if not re.fullmatch(r"[a-z']+", word) or len(word) > helper["MAX_WORD_LENGTH"] or not pronunciations:
            continue
        target = helper["cmu_pronunciation_to_ipa"](pronunciations[0])
        if target is None or len(target) + 1 > helper["MAX_PHONE_LENGTH"]:
            continue
        eligible += 1
        alternatives += len(pronunciations) > 1
        if word not in used:
            test_pool.append((word, target))
    test = random.Random(20261130).sample(test_pool, 1024)
    test_words, test_targets = zip(*test)
    checkpoint = args.artifacts / "g2p_model.keras"
    model = keras.models.load_model(checkpoint, compile=False)
    encoder, decoder = inference_layers(model)
    vocab = json.loads((args.artifacts / "g2p_vocab.json").read_text(encoding="utf-8"))
    decode = helper["greedy_decode"]
    check_words, check_targets = zip(*validation[:256])
    val_lstm = score(check_targets, decode(check_words, encoder, decoder, vocab["characters"], vocab["phonemes"]))
    prediction_lstm = decode(test_words, encoder, decoder, vocab["characters"], vocab["phonemes"])
    candidates, candidate_scores = {}, []
    for ngrams in [(2, 4), (2, 5), (3, 5)]:
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=ngrams,
                                     dtype=np.float32, sublinear_tf=True)
        matrix = vectorizer.fit_transform(["^" + word + "$" for word in fit_words])
        k_nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(matrix)
        nearest = k_nn.kneighbors(vectorizer.transform(["^" + word + "$" for word in val_words]),
                                  return_distance=False)
        predictions = fit_targets[nearest[:, 0]]
        stats = score(val_targets, predictions)
        candidate_scores.append(dict(ngrams=ngrams, **stats))
        candidates[ngrams] = (vectorizer, k_nn)
        print(ngrams, stats, flush=True)
    best = min(candidate_scores, key=lambda row: (row["symbol_error_rate"], -row["exact_accuracy"]))
    vectorizer, k_nn = candidates[best["ngrams"]]
    nearest = k_nn.kneighbors(vectorizer.transform(["^" + word + "$" for word in test_words]),
                              return_distance=False)
    prediction_baseline = fit_targets[nearest[:, 0]]
    examples = [dict(word=w, reference=r, lstm=a, nearest_neighbour=b)
                for w, r, a, b in zip(test_words, test_targets, prediction_lstm, prediction_baseline)]
    sizes = defaultdict(list)
    for row in examples:
        size = len(row["word"])
        sizes["1–4" if size <= 4 else "5–8" if size <= 8 else "9+"].append(row)
    bucket_scores = {key: {model: score([r["reference"] for r in rows], [r[model] for r in rows])
                           for model in ("lstm", "nearest_neighbour")} for key, rows in sizes.items()}
    report = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "dictionary_words": len(dictionary), "dictionary_entries": len(cmudict.entries()),
        "eligible_words": eligible, "eligible_with_alternates": alternatives,
        "train_count": len(train), "validation_count": len(validation), "disjoint_test_pool": len(test_pool),
        "vocab_sizes": [len(vocab["characters"]), len(vocab["phonemes"])],
        "data": data_summary, "baseline_tuning": candidate_scores, "selected_ngrams": best["ngrams"],
        "validation_lstm_256": val_lstm, "test_lstm": score(test_targets, prediction_lstm),
        "test_nearest_neighbour": score(test_targets, prediction_baseline),
        "test_by_word_length": bucket_scores, "versions": {
            "keras": keras.__version__, "torch": torch.__version__, "numpy": np.__version__},
    }
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "held_out_predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(examples[0]))
        writer.writeheader()
        writer.writerows(examples)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
