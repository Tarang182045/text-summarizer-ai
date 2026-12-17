
import streamlit as st
import torch
import re
from transformers import T5ForConditionalGeneration, T5Tokenizer

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="TextSummarizer AI",
    page_icon="📝",
    layout="centered"
)

# ---------------------------------
# MODEL CONFIGURATION
# ---------------------------------
MODEL_ID = "Tarang1820/text-summarizer-t5"

LENGTH_SETTINGS = {
    "Short": {"min": 10, "max": 40},
    "Medium": {"min": 25, "max": 80},
    "Long": {"min": 45, "max": 130}
}

# ---------------------------------
# LOAD TRAINED MODEL
# ---------------------------------
@st.cache_resource
def load_model():
    tokenizer = T5Tokenizer.from_pretrained(MODEL_ID)

    model = T5ForConditionalGeneration.from_pretrained(
        MODEL_ID
    )

    device = torch.device("cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


# ---------------------------------
# CLEAN INPUT TEXT
# ---------------------------------
def clean_data(text):
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()


# ---------------------------------
# SUMMARIZATION FUNCTION
# ---------------------------------
def summarize_dialogue(dialogue, summary_length, tokenizer, model, device):

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError("Please enter some text to summarize.")

    settings = LENGTH_SETTINGS[summary_length]

    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            min_new_tokens=settings["min"],
            max_new_tokens=settings["max"],
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )

    summary = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return summary.strip()


# ---------------------------------
# CUSTOM CSS
# ---------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #ffffff;
}
.main-title {
    text-align: center;
    color: #60a5fa;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 16px;
    margin-bottom: 30px;
}
.stTextArea textarea {
    background-color: #172033;
    color: white;
    border-radius: 10px;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}
div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------
# APPLICATION HEADER
# ---------------------------------
st.markdown(
    '<div class="main-title">📝 TextSummarizer AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Transform long conversations into clear, '
    'meaningful summaries using a trained T5 Transformer model.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------------------------
# LOAD MODEL
# ---------------------------------
try:
    with st.spinner("Loading AI model... Please wait."):
        tokenizer, model, device = load_model()

    st.success("AI model is ready!")

except Exception as e:
    st.error("Unable to load the AI model. Please refresh and try again.")
    st.exception(e)
    st.stop()


# ---------------------------------
# TEXT INPUT
# ---------------------------------
st.subheader("Enter Your Text")

dialogue = st.text_area(
    "Paste your conversation or text below:",
    height=220,
    max_chars=20000,
    placeholder="Enter the text you want to summarize..."
)

word_count = len(dialogue.split())
character_count = len(dialogue)

st.caption(
    f"Words: {word_count} | Characters: {character_count} / 20,000"
)


# ---------------------------------
# SUMMARY LENGTH
# ---------------------------------
st.subheader("Choose Summary Length")

summary_length = st.radio(
    "Summary length:",
    ["Short", "Medium", "Long"],
    horizontal=True,
    index=1
)


# ---------------------------------
# GENERATE SUMMARY
# ---------------------------------
if st.button("✨ Generate Summary", use_container_width=True):

    if not dialogue.strip():
        st.warning("Please enter some text before generating a summary.")

    else:
        try:
            with st.spinner("AI is generating your summary..."):
                summary = summarize_dialogue(
                    dialogue,
                    summary_length,
                    tokenizer,
                    model,
                    device
                )

            st.session_state["summary"] = summary
            st.session_state["summary_length"] = summary_length

        except ValueError as e:
            st.warning(str(e))

        except Exception as e:
            st.error("Something went wrong while generating the summary.")
            st.exception(e)


# ---------------------------------
# DISPLAY SUMMARY
# ---------------------------------
if "summary" in st.session_state:

    st.divider()
    st.subheader("Generated Summary")

    st.info(
        f"Selected length: {st.session_state['summary_length']}"
    )

    st.text_area(
        "Your AI-generated summary:",
        value=st.session_state["summary"],
        height=180
    )

    summary_words = len(st.session_state["summary"].split())

    st.caption(f"Summary word count: {summary_words}")

    st.download_button(
        label="⬇️ Download Summary",
        data=st.session_state["summary"],
        file_name="summary.txt",
        mime="text/plain",
        use_container_width=True
    )

    if st.button("🗑️ Clear Summary"):
        del st.session_state["summary"]
        del st.session_state["summary_length"]
        st.rerun()


# ---------------------------------
# FOOTER
# ---------------------------------
st.divider()

st.markdown(
    "<center>Built with ❤️ using Python, Streamlit and T5 Transformer</center>",
    unsafe_allow_html=True
)
