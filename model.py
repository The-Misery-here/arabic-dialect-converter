from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from preprocessing import preprocess


# Load model and tokenizer
model_name = "Murhaf/AraT5-MSAizer"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def convert_to_msa(text):

    # Clean text
    clean_text = preprocess(text)

    # Tokenize input
    inputs = tokenizer(clean_text, return_tensors="pt")

    # Generate output
    outputs = model.generate(
    **inputs,
    max_new_tokens=12,
    num_beams=5,
    repetition_penalty=4.0,
    no_repeat_ngram_size=5,
    early_stopping=True,
    do_sample=False
)

    # Decode output
    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )

    return result

