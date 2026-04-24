import pickle

def save_data(filename, data):
    #Storing data with labels
    a_file = open(filename, "wb")
    pickle.dump(data, a_file)
    a_file.close()
    

def load_data(filename):
    a_file = open(filename, "rb")
    output = pickle.load(a_file)
    a_file.close()
    return output

# def load_data_split(filename, split):
#     a_file = open(filename, "rb")
#     output = pickle.load(a_file)
#     a_file.close()
#     return output[:split], output[split:]

FEW_SHOT_TEST_SPLIT = 10

def load_data_split(filename, number_of_few_shots, number_of_tests):
    a_file = open(filename, "rb")
    output = pickle.load(a_file)
    a_file.close()
    assert number_of_few_shots <= FEW_SHOT_TEST_SPLIT, f"The largest number of few shot can only be 100, we received {number_of_few_shots}"
    if not number_of_tests is None:
        assert number_of_tests <= len(output) - FEW_SHOT_TEST_SPLIT,  f"The largest number of test for this task can only be {len(output) - FEW_SHOT_TEST_SPLIT}, we received {number_of_tests}"
    else:
        number_of_tests = len(output) - FEW_SHOT_TEST_SPLIT
    allow_few_shots, allow_tests = output[:FEW_SHOT_TEST_SPLIT], output[FEW_SHOT_TEST_SPLIT:]
    return allow_few_shots[:number_of_few_shots], allow_tests[:number_of_tests]

MODEL_NAME_TO_MAXIMUM_CONTEXT_LENGTH_MAP = {
    # Keys match model.config._name_or_path.lower().split('/')[-1].
    # Values are the model's standard maximum context length.
    "gpt2-xl": 1024,
    "gpt2-large": 1024,
    "gpt2-medium": 1024,
    "eleutherai_gpt-j-6b": 2048,
    "llama-2-7b-hf": 4096,
    # Llama-3 8B Instruct: accept both the Meta repo name and legacy short keys.
    "llama3-8b-instruct": 8192,
    "meta-llama-3-8b-instruct": 8192,
    "meta-llama-3-8b": 8192,
    # Local weight-directory names (e.g., 'weights', 'weights_llama').
    "weights": 8192,
    "weights_llama": 8192,
}

def get_max_context_length(model, tokenizer):
    """Infer the model's maximum context length.

    Precedence:
      1) tokenizer.model_max_length (ignoring absurdly large sentinel values)
      2) model.config.max_position_embeddings
      3) Heuristic + name-based lookup table
      4) Conservative default (2048)
    """
    # 1) Tokenizer-declared max length.
    try:
        max_len = getattr(tokenizer, "model_max_length", None)
        if isinstance(max_len, int) and 0 < max_len < 1_000_000:
            return int(max_len)
    except Exception:
        pass

    # 2) Max position embeddings from the model config.
    try:
        cfg_val = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        if isinstance(cfg_val, int) and cfg_val > 0:
            return int(cfg_val)
    except Exception:
        pass

    # 3) Name-based heuristic + lookup fallback.
    try:
        name_tail = str(getattr(getattr(model, "config", None), "_name_or_path", "")).lower().split("/")[-1]
        if name_tail in MODEL_NAME_TO_MAXIMUM_CONTEXT_LENGTH_MAP:
            return MODEL_NAME_TO_MAXIMUM_CONTEXT_LENGTH_MAP[name_tail]
        name_full = str(getattr(getattr(model, "config", None), "_name_or_path", "")).lower()
        if "llama-3" in name_full or "llama3" in name_full or "meta-llama" in name_full:
            return 8192
        if "llama" in name_full:
            return 4096
        if "gpt-j" in name_full:
            return 2048
    except Exception:
        pass

    # 4) Final fallback.
    return 2048