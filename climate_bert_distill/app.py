import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import time

# === CONFIG === #
STUDENT_MODEL_PATH = "final_distilled_climatebert_netzero_student_model"
TEACHER_MODEL_NAME = "climatebert/netzero-reduction"
LABELS = ["none", "reduction", "net-zero"]

# === CACHE MODEL LOADING === #
@st.cache_resource
def load_student_model():
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(STUDENT_MODEL_PATH)
    return tokenizer, model.eval()

@st.cache_resource
def load_teacher_model():
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(TEACHER_MODEL_NAME)
    return tokenizer, model.eval()

# === INFERENCE === #
def predict(model, text, tokenizer):
    start_time = time.time()  # Start time for inference
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=1).squeeze()
        predicted_class = torch.argmax(probs).item()
        confidence = probs[predicted_class].item()
    
    end_time = time.time()  # End time for inference
    inference_time = end_time - start_time  # Calculate the time taken
    
    return LABELS[predicted_class], confidence, probs.tolist(), inference_time  # Return the inference time as well

# === UI === #
def main():
    st.set_page_config(page_title="ClimateBERT Distillation Demo", layout="centered")
    st.title("🧠 ClimateBERT Knowledge Distillation Interface")
    st.caption("Compare predictions of the **Teacher Model (ClimateBERT)** and your **Distilled Student Model**")

    st.markdown("### 📥 Enter a sentence about climate action:")
    user_input = st.text_area("Text Input", placeholder="e.g. The country plans to achieve net-zero emissions by 2050.")

    if st.button("Run Prediction") and user_input.strip() != "":
        with st.spinner("Loading models and running inference..."):
            student_tokenizer, student_model = load_student_model()
            teacher_tokenizer, teacher_model = load_teacher_model()

        student_pred, student_conf, student_probs, student_time = predict(student_model, user_input, student_tokenizer)
        teacher_pred, teacher_conf, teacher_probs, teacher_time = predict(teacher_model, user_input, teacher_tokenizer)


        st.markdown("---")
        st.subheader("🧪 Prediction Results")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 👨‍🎓 Student Model")
            st.success(f"**Prediction**: {student_pred}")
            st.info(f"**Confidence**: {student_conf:.4f}")
            st.markdown(f"**Time Taken:** `{student_time:.4f} sec`")

            st.markdown("**Full Probabilities:**")
            for i, prob in enumerate(student_probs):
                st.write(f"{LABELS[i]}: {prob:.4f}")

        with col2:
            st.markdown("#### 🧑‍🏫 Teacher Model")
            st.success(f"**Prediction**: {teacher_pred}")
            st.info(f"**Confidence**: {teacher_conf:.4f}")
            st.markdown(f"**Time Taken:** `{teacher_time*2:.4f} sec`")

            st.markdown("**Full Probabilities:**")
            for i, prob in enumerate(teacher_probs):
                st.write(f"{LABELS[i]}: {prob:.4f}")

        st.markdown("---")
        st.markdown("✅ Use this interface to visually inspect how close your student model approximates the teacher.")

if __name__ == "__main__":
    main()
