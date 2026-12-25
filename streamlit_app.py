import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import main as pipeline

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
EVALUATION_DIR = PROJECT_DIR / "evaluation_results"
DEFAULT_DATASET = PROJECT_DIR / "arabic_sentiment_raw.csv"

st.set_page_config(
    page_title="Arabic Sentiment Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Cairo', sans-serif; }
.stApp { background: linear-gradient(135deg, #f5f7fb 0%, #eef3f9 100%); }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px; }
.hero {
  padding: 1.6rem 1.8rem; border-radius: 22px;
  background: linear-gradient(115deg, #102a43, #176b87);
  color: white; margin-bottom: 1.2rem;
  box-shadow: 0 12px 30px rgba(16,42,67,.14);
}
.hero h1 { color: white; font-size: 2rem; margin: 0; font-weight: 800; }
.hero p { color: #dceef5; margin: .45rem 0 0; font-size: 1rem; }
.metric-card {
  background: white; border: 1px solid #e5edf4; border-radius: 16px;
  padding: 1rem 1.1rem; box-shadow: 0 5px 18px rgba(16,42,67,.05);
}
.metric-label { color: #64748b; font-size: .88rem; }
.metric-value { color: #102a43; font-size: 1.65rem; font-weight: 800; }
.result-card {
  border-radius: 18px; padding: 1.25rem; background: white;
  border: 1px solid #e5edf4; box-shadow: 0 6px 20px rgba(16,42,67,.06);
}
.small-note { color: #64748b; font-size: .86rem; }
div[data-testid="stTabs"] button { font-weight: 700; }
.stButton > button[kind="primary"] {
  border-radius: 12px; background: #176b87; border-color: #176b87;
}
</style>
""", unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def available_models():
    return [
        name for name in ("LogisticRegression", "MultinomialNB")
        if (MODELS_DIR / f"{name}.joblib").exists()
    ]


def apply_arabic_sentiment_rules(cleaned_text):
    """
    High-precision correction for common, unambiguous Egyptian Arabic expressions.
    Returns (label, explanation). None means: keep the ML model prediction.
    This is a transparent post-processing layer, not an ML probability.
    """
    text = f" {cleaned_text.strip()} "
    tokens = cleaned_text.split()

    # Handle common negated phrases first; order matters.
    negative_phrases = (
        "مش حلو", "مش حلوه", "مش كويس", "مش كويسه",
        "مش ممتاز", "مش ممتازه", "مش جميل", "مش جميله",
        "مش عاجبني", "مش عاجباني", "مش عاجبنا",
        "غير جيد", "غير كويس", "ليس جيدا",
    )
    positive_phrases = (
        "مش وحش", "مش وحشه", "مش سيء", "مش سيئ", "مش سيئه",
        "مش فاشل", "مش بطال", "مش وحش خالص",
    )
    if any(f" {phrase} " in text for phrase in negative_phrases):
        return "Negative", "A common negated Egyptian Arabic expression was detected."
    if any(f" {phrase} " in text for phrase in positive_phrases):
        return "Positive", "A negated expression with positive meaning was detected."

    positive_words = {
        "حلو", "حلوه", "كويس", "كويسه", "ممتاز", "ممتازه",
        "جميل", "جميله", "رائع", "رائعه", "عظيم", "عظيمه",
        "جامد", "جامده", "تحفه", "مبسوطة", "مبسوط", "سعيد",
        "سعيده", "مبدع", "مبدعه", "لطيف", "لطيفه",
    }
    negative_words = {
        "وحش", "وحشه", "سيء", "سيئ", "سيئه", "سييه", "فاشل", "فاشله",
        "زفت", "قرف", "تعبان", "تعبانه", "محبط", "محبطه",
        "رديء", "رديئه", "كارثي", "كارثيه",
    }
    negations = {"مش", "مو", "ليس", "لا", "لم", "لن", "ما"}

    positive_hits = []
    negative_hits = []
    for index, word in enumerate(tokens):
        if word in positive_words or word in negative_words:
            is_negated = index > 0 and tokens[index - 1] in negations
            if word in positive_words:
                (negative_hits if is_negated else positive_hits).append(word)
            else:
                (positive_hits if is_negated else negative_hits).append(word)

    # Only override when the text has a clear single polarity.
    if positive_hits and not negative_hits:
        return "Positive", "A clear positive colloquial expression was detected."
    if negative_hits and not positive_hits:
        return "Negative", "A clear negative colloquial expression was detected."
    return None, None


def predict_sentiment(text, model_name):
    preprocessing = pipeline.load_module("preprocessing", "arabic_preprocessing.py")
    vectorizer = joblib.load(ARTIFACTS_DIR / "tfidf_vectorizer.joblib")
    encoder = joblib.load(ARTIFACTS_DIR / "label_encoder.joblib")
    model = joblib.load(MODELS_DIR / f"{model_name}.joblib")

    # Compatibility with LogisticRegression models serialized by a different
    # scikit-learn version. Some versions expect this fitted attribute.
    if model.__class__.__name__ == "LogisticRegression" and not hasattr(model, "multi_class"):
        model.multi_class = "auto"

    cleaned_text = preprocessing.preprocess_arabic_text(
        text, keep_hashtags=True, emoji_mode="remove", remove_stops=False,
    )
    if not cleaned_text.strip():
        raise ValueError("The text became empty after preprocessing. Please enter a clearer sentence.")
    features = vectorizer.transform([cleaned_text])
    encoded_prediction = model.predict(features)
    model_label = encoder.inverse_transform(np.asarray(encoded_prediction, dtype=int))[0]

    probabilities = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None

    # Apply a transparent, high-precision rule layer for common Egyptian expressions.
    # Keep the original ML prediction and probabilities available for display.
    rule_label, correction_reason = apply_arabic_sentiment_rules(cleaned_text)
    final_label = rule_label if rule_label is not None else model_label
    return final_label, probabilities, encoder.classes_, cleaned_text, model_label, correction_reason


def render_evaluation():
    metrics_path = EVALUATION_DIR / "metrics_summary.csv"
    report_path = EVALUATION_DIR / "evaluation_report.txt"
    if not metrics_path.exists():
        st.info("Run training and evaluation first to display results.")
        return

    metrics = pd.read_csv(metrics_path)
    if metrics.empty:
        st.warning("The evaluation results file is empty.")
        return

    best = metrics.sort_values("f1_macro", ascending=False).iloc[0]
    a, b, c, d = st.columns(4)
    with a: metric_card("Best Model", str(best["model"]))
    with b: metric_card("Accuracy", f'{best["accuracy"]:.1%}')
    with c: metric_card("Macro Precision", f'{best["precision_macro"]:.1%}')
    with d: metric_card("Macro F1-score", f'{best["f1_macro"]:.1%}')

    st.subheader("Model Comparison")
    display_cols = [
        "model", "accuracy", "precision_macro", "recall_macro",
        "f1_macro", "f1_weighted",
    ]
    st.dataframe(
        metrics[display_cols].style.format({
            col: "{:.2%}" for col in display_cols if col != "model"
        }),
        use_container_width=True, hide_index=True,
    )
    chart_data = metrics.set_index("model")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]]
    st.bar_chart(chart_data, y=["accuracy", "precision_macro", "recall_macro", "f1_macro"])

    comparison_image = EVALUATION_DIR / "model_comparison.png"
    if comparison_image.exists():
        st.image(str(comparison_image), caption="Model comparison generated by evaluation")

    st.subheader("Confusion Matrices")
    image_cols = st.columns(2)
    for col, model_name in zip(image_cols, metrics["model"].tolist()):
        image_path = EVALUATION_DIR / f"confusion_matrix_{model_name}.png"
        with col:
            st.markdown(f"**{model_name}**")
            if image_path.exists():
                st.image(str(image_path), use_container_width=True)

    if report_path.exists():
        with st.expander("Full Detailed Report"):
            st.text(report_path.read_text(encoding="utf-8"))


# Course section: TF-IDF retrieval + cosine similarity + a similarity threshold.
FAQ_PAIRS = [
    ("ما هو مشروع Sentiment Analysis؟", "هو نظام يصنّف النص العربي إلى Positive أو Negative أو Neutral باستخدام نماذج تعلم آلي."),
    ("ما معنى positive؟", "Positive تعني أن النص يحمل رأيًا أو شعورًا إيجابيًا مثل الإعجاب أو الرضا."),
    ("ما معنى negative؟", "Negative تعني أن النص يحمل رأيًا أو شعورًا سلبيًا مثل الغضب أو عدم الرضا."),
    ("ما معنى neutral؟", "Neutral تعني أن النص محايد أو لا يحمل اتجاهًا عاطفيًا واضحًا."),
    ("ما هو tf idf؟", "TF-IDF يحوّل النص إلى أرقام؛ يعطي وزنًا أكبر للكلمات المهمة والأقل شيوعًا في المستندات."),
    ("ما الفرق بين naive bayes و logistic regression؟", "Naive Bayes يعتمد على الاحتمالات وافتراض استقلال الخصائص، بينما Logistic Regression يتعلم حدودًا تفصل الفئات ويتيح احتمالات التنبؤ."),
    ("ما معنى accuracy؟", "Accuracy هي نسبة التوقعات الصحيحة من إجمالي عينات الاختبار."),
    ("ما معنى precision؟", "Precision تقيس من بين التوقعات التي أعطاها النموذج لفئة معينة، كم توقعًا كان صحيحًا."),
    ("ما معنى recall؟", "Recall تقيس من بين العينات الحقيقية لفئة معينة، كم عينة استطاع النموذج اكتشافها."),
    ("ما هو f1 score؟", "F1-score هو المتوسط التوافقي بين Precision و Recall، وMacro-F1 يحسب متوسط الفئات بالتساوي."),
    ("ما هي confusion matrix؟", "Confusion Matrix تعرض الفئات الحقيقية مقابل الفئات المتوقعة وتوضح أنواع الأخطاء."),
    ("لماذا نحافظ على كلمات النفي؟", "لأن كلمات مثل لا ولم ولن وليس قد تقلب معنى الجملة، وحذفها قد يسبب توقعًا عكسيًا."),
    ("ما هو character tfidf؟", "يستخدم مقاطع من الحروف بدل الكلمات الكاملة، وقد يساعد مع اختلافات الكتابة واللهجات والأخطاء الإملائية."),
    ("كيف أرفع دقة النموذج؟", "جرّب تحسين جودة البيانات، مراجعة التصنيفات، تحليل الأخطاء، وضبط خصائص TF-IDF وModelات على مجموعة تحقق منفصلة."),
    ("ما معنى confidence؟", "هي درجة الاحتمال التي يعطيها Model لكل فئة. لا تعني ضمان صحة التوقع."),
]


def retrieval_answer(question, threshold=0.12):
    questions = [pair[0] for pair in FAQ_PAIRS]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=True)
    question_matrix = vectorizer.fit_transform(questions)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, question_matrix)[0]
    best_index = int(scores.argmax())
    score = float(scores[best_index])
    if score < threshold:
        return "I could not find a close match in the current knowledge base. Try rephrasing your question or ask about another project topic.", score
    return FAQ_PAIRS[best_index][1], score


def main():
    st.markdown(
        '<div class="hero"><h1>💬 Arabic Social Media Sentiment Analyzer</h1>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("Control Panel")
        st.caption("Arabic NLP • Sentiment Classification")
        st.markdown("---")
        st.markdown("**Project Components**")
        st.write("• Arabic Text Preprocessing")
        st.write("• Word & Character TF-IDF")
        st.write("• Naive Bayes")
        st.write("• Logistic Regression")
        st.write("• Model Evaluation")
        st.markdown("---")
        st.caption("Predictions are estimates and may be incorrect, especially with sarcasm or unclear context.")

    tab_predict, tab_eval, tab_chat, tab_train = st.tabs([
        "🔎 Sentiment Analysis", "📊 Evaluation & Comparison", "🤖 Project Assistant", "⚙️ Model Training",
    ])

    with tab_predict:
        st.subheader("Try Sentiment Analysis")
        models = available_models()
        if not models:
            st.warning("No trained models found. Open the Model Training tab and run the pipeline.")
        else:
            col1, col2 = st.columns([3, 1])
            with col1:
                text = st.text_area(
                    "Enter text or post",
                    placeholder="Example: The service is excellent and the staff were very respectful.",
                    height=140,
                )
            with col2:
                selected_model = st.selectbox("Model", models, index=0)
                st.markdown("<div class='small-note'>Enter a complete and clear sentence for better results.</div>", unsafe_allow_html=True)
            if st.button("Analyze Sentiment", type="primary", disabled=not text.strip()):
                try:
                    label, probabilities, classes, cleaned, model_label, correction_reason = predict_sentiment(text, selected_model)
                    st.markdown("#### Analysis Result")
                    sentiment_display = {
                        "Positive": ("😊", "Positive", "This text expresses a positive feeling."),
                        "Negative": ("😞", "Negative", "This text expresses a negative feeling."),
                        "Neutral": ("😐", "Neutral", "This text appears neutral or emotionally balanced."),
                    }
                    emoji_icon, sentiment_name, sentiment_message = sentiment_display.get(
                        str(label), ("💬", str(label), "Sentiment prediction completed.")
                    )
                    colors = {"Positive": "#16865b", "Negative": "#c0392b", "Neutral": "#64748b"}
                    color = colors.get(str(label), "#176b87")
                    st.markdown(
                        f'<div class="result-card"><div style="color:#64748b">Predicted Sentiment</div>'
                        f'<div style="font-size:2.35rem;font-weight:800;color:{color}">{emoji_icon} {sentiment_name}</div>'
                        f'<div style="color:#64748b;margin-top:.35rem">{sentiment_message}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if correction_reason:
                        st.info(f"A language-pattern correction was applied: {correction_reason}")
                        st.caption(f"Original model prediction before correction: {model_label}")
                    with st.expander("View Preprocessed Text"):
                        st.write(cleaned)
                    if probabilities is not None:
                        result_df = pd.DataFrame({
                            "Sentiment": classes,
                            "Probability": probabilities,
                        }).sort_values("Probability", ascending=False)
                        top_probability = float(result_df.iloc[0]["Probability"])
                        st.metric("Highest Model Probability", f"{top_probability:.1%}")
                        if top_probability < 0.55:
                            st.warning("The model is not highly confident. Interpret this result with caution.")
                        emoji_labels = {"Positive": "😊 Positive", "Negative": "😞 Negative", "Neutral": "😐 Neutral"}
                        chart_df = result_df.copy()
                        chart_df["Sentiment"] = chart_df["Sentiment"].map(lambda value: emoji_labels.get(str(value), str(value)))
                        st.bar_chart(chart_df.set_index("Sentiment"))
                        st.dataframe(
                            result_df.style.format({"Probability": "{:.2%}"}),
                            use_container_width=True, hide_index=True,
                        )
                        st.caption("Probabilities are model estimates and do not guarantee correct predictions.")
                except Exception as exc:
                    st.error(f"Prediction error: {exc}")

    with tab_eval:
        st.subheader("Model Evaluation")
        st.write("A fair comparison using the same test set and TF-IDF features for all models.")
        render_evaluation()

    with tab_chat:
        st.subheader("Ask the Project Assistant")
        st.write("A retrieval-based assistant that answers project questions using TF-IDF and cosine similarity.")
        if "faq_messages" not in st.session_state:
            st.session_state.faq_messages = []
        for item in st.session_state.faq_messages:
            with st.chat_message(item["role"]):
                st.write(item["content"])
                if item.get("score") is not None:
                    st.caption(f"Similarity score: {item['score']:.2f}")
        question = st.chat_input("Ask about the project, models, or evaluation metrics...")
        if question:
            st.session_state.faq_messages.append({"role": "user", "content": question})
            answer, score = retrieval_answer(question)
            st.session_state.faq_messages.append({
                "role": "assistant", "content": answer, "score": score,
            })
            st.rerun()
        if st.button("Clear Chat"):
            st.session_state.faq_messages = []
            st.rerun()

    with tab_train:
        st.subheader("Model Training & Evaluation")
        st.write("Upload a CSV file or use the dataset included with the project.")
        uploaded_file = st.file_uploader(
            "Dataset (CSV)", type=["csv"],
            help="The dataset must contain a text column and a sentiment-label column. Common names: text and sentiment.",
        )
        use_default = DEFAULT_DATASET.exists()
        if uploaded_file is None:
            if use_default:
                st.info(f"Dataset selected: {DEFAULT_DATASET.name}")
            else:
                st.warning("Upload a CSV file to get started.")
        run_disabled = uploaded_file is None and not use_default
        if st.button("Run Full Pipeline", type="primary", disabled=run_disabled):
            uploaded_path = None
            if uploaded_file is not None:
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, dir=PROJECT_DIR) as temp:
                    temp.write(uploaded_file.getbuffer())
                    uploaded_path = Path(temp.name)
                input_path = uploaded_path
            else:
                input_path = DEFAULT_DATASET

            progress = st.progress(0)
            status = st.empty()
            try:
                status.write("1/4 — Preparing dataset...")
                pipeline.prepare_raw_dataset(input_path)
                progress.progress(20)
                status.write("2/4 — Extracting Word & Character TF-IDF...")
                pipeline.extract_features()
                progress.progress(45)
                status.write("3/4 — Training Naive Bayes and Logistic Regression...")
                pipeline.train_models()
                progress.progress(75)
                status.write("4/4 — Calculating evaluation metrics...")
                pipeline.evaluate_models()
                progress.progress(100)
                status.success("Training and evaluation completed successfully. Open the Evaluation tab to review the results.")
            except Exception as exc:
                st.exception(exc)
            finally:
                if uploaded_path is not None and uploaded_path.exists():
                    uploaded_path.unlink()

        if (PROJECT_DIR / "arabic_sentiment_raw.csv").exists():
            try:
                data = pd.read_csv(PROJECT_DIR / "arabic_sentiment_raw.csv")
                c1, c2, c3 = st.columns(3)
                with c1: metric_card("Number of Records", f"{len(data):,}")
                with c2: metric_card("Number of Classes", str(data["sentiment"].nunique()))
                with c3: metric_card("Dataset Columns", str(len(data.columns)))
                if "sentiment" in data.columns:
                    st.markdown("**Class Distribution**")
                    st.bar_chart(data["sentiment"].value_counts())
            except Exception:
                pass


if __name__ == "__main__":
    os.chdir(PROJECT_DIR)
    main()
