"""
src/evaluation/metrics.py
==========================
Evaluation metrics for the Medical Image Captioning project.

Metrics implemented:
    - BLEU-1, BLEU-2, BLEU-3, BLEU-4  (via NLTK sentence_bleu, SmoothingFunction.method4)
    - METEOR                            (via NLTK meteor_score, max over references)

All metric functions clean the generated and reference captions before scoring
(remove <start>/<end> tokens, strip whitespace, lowercase).
"""

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize


def calculate_bleu_scores(
    generated: str,
    references: list
) -> dict:
    """Compute BLEU-1 through BLEU-4 for a single generated caption.

    Uses ``SmoothingFunction().method4`` to handle short captions.

    Args:
        generated: Generated caption string (already cleaned, no special tokens).
        references: List of reference caption strings (cleaned, no special tokens).

    Returns:
        Dictionary with keys ``'BLEU-1'``, ``'BLEU-2'``, ``'BLEU-3'``, ``'BLEU-4'``.
        All values are floats in [0, 1]. Returns 0.0 for all metrics on error.
    """
    generated_tokens = word_tokenize(generated)
    reference_tokens_list = [word_tokenize(ref) for ref in references]
    smoothie = SmoothingFunction().method4

    try:
        return {
            'BLEU-1': sentence_bleu(reference_tokens_list, generated_tokens, (1, 0, 0, 0), smoothie),
            'BLEU-2': sentence_bleu(reference_tokens_list, generated_tokens, (0.5, 0.5, 0, 0), smoothie),
            'BLEU-3': sentence_bleu(reference_tokens_list, generated_tokens, (0.33, 0.33, 0.33, 0), smoothie),
            'BLEU-4': sentence_bleu(reference_tokens_list, generated_tokens, (0.25, 0.25, 0.25, 0.25), smoothie),
        }
    except Exception:
        return {'BLEU-1': 0.0, 'BLEU-2': 0.0, 'BLEU-3': 0.0, 'BLEU-4': 0.0}


def calculate_meteor_score(
    generated: str,
    references: list
) -> float:
    """Compute the METEOR score for a single generated caption.

    Returns the maximum METEOR score across all reference captions.

    Args:
        generated: Generated caption string (cleaned, no special tokens).
        references: List of reference caption strings (cleaned).

    Returns:
        Maximum METEOR score (float in [0, 1]). Returns 0.0 on error.
    """
    try:
        scores = [
            meteor_score([ref.split()], generated.split())
            for ref in references
        ]
        return max(scores) if scores else 0.0
    except Exception:
        return 0.0


def calculate_metrics(
    generated: str,
    references: list
) -> dict:
    """Compute all evaluation metrics for a single generated caption.

    Args:
        generated: Generated caption string (cleaned, no special tokens).
        references: List of reference caption strings (cleaned).

    Returns:
        Dictionary with keys:
            - ``'BLEU-1'``, ``'BLEU-2'``, ``'BLEU-3'``, ``'BLEU-4'``
            - ``'METEOR'``
    """
    bleu = calculate_bleu_scores(generated, references)
    meteor = calculate_meteor_score(generated, references)
    return {**bleu, 'METEOR': meteor}


def _clean_caption(caption: str) -> str:
    """Strip <start>/<end> tokens and normalize whitespace.

    Args:
        caption: Raw caption string that may include special tokens.

    Returns:
        Cleaned lowercase caption string.
    """
    cleaned = caption.replace('<start>', '').replace('<end>', '')
    cleaned = cleaned.replace('startgt', '').replace('endgt', '')
    return ' '.join(cleaned.split()).lower().strip()


def evaluate_dataset(
    image_files: list,
    test_data: dict,
    generate_fn,
    model,
    vocab,
    device,
    transform=None,
    images_dir: str = None,
) -> tuple:
    """Run evaluation over the entire test set.

    Args:
        image_files: List of image filenames in the test directory.
        test_data: Dict mapping image filename → list of raw reference captions.
        generate_fn: Caption generation function with signature
                     ``generate_fn(image_path, model, vocab, transform, device) → str``.
        model: The loaded image captioning model (in eval mode).
        vocab: Vocabulary instance.
        device: Inference device.
        transform: Image transform to apply before passing to generate_fn.
        images_dir: Base directory for test images.

    Returns:
        Tuple ``(results_data, summary)`` where:
            - ``results_data``: List of per-image result dicts with keys
              ``img_file``, ``generated_caption``, ``reference_captions``,
              ``bleu_scores``, ``meteor_score``.
            - ``summary``: Dict of average BLEU-1/2/3/4 and METEOR across all images.
    """
    import os
    results_data = []

    for i, img_file in enumerate(image_files):
        print(f"  Processing image {i + 1}/{len(image_files)}: {img_file}", end='\r')
        img_path = os.path.join(images_dir, img_file) if images_dir else img_file
        reference_captions = test_data.get(img_file, [])

        if not reference_captions:
            continue

        generated_caption = generate_fn(img_path, model, vocab, transform, device)

        # Clean generated and reference captions for scoring
        clean_gen = _clean_caption(generated_caption)
        clean_refs = [_clean_caption(ref) for ref in reference_captions]

        results_data.append({
            'img_file': img_file,
            'img_path': img_path,
            'generated_caption': generated_caption,
            'reference_captions': reference_captions,
            'bleu_scores': calculate_bleu_scores(clean_gen, clean_refs),
            'meteor_score': calculate_meteor_score(clean_gen, clean_refs),
        })

    print()  # newline after \r progress

    if not results_data:
        return results_data, {}

    # Aggregate summary
    count = len(results_data)
    totals = {'bleu1': 0, 'bleu2': 0, 'bleu3': 0, 'bleu4': 0, 'meteor': 0}
    for res in results_data:
        totals['bleu1'] += res['bleu_scores']['BLEU-1']
        totals['bleu2'] += res['bleu_scores']['BLEU-2']
        totals['bleu3'] += res['bleu_scores']['BLEU-3']
        totals['bleu4'] += res['bleu_scores']['BLEU-4']
        totals['meteor'] += res['meteor_score']

    summary = {
        'n_images': count,
        'BLEU-1': totals['bleu1'] / count,
        'BLEU-2': totals['bleu2'] / count,
        'BLEU-3': totals['bleu3'] / count,
        'BLEU-4': totals['bleu4'] / count,
        'METEOR': totals['meteor'] / count,
    }

    return results_data, summary
