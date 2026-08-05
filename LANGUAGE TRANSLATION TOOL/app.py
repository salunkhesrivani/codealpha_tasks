from flask import Flask, render_template, request
from deep_translator import GoogleTranslator

app = Flask(__name__)

languages = {
    "auto": "Auto Detect",
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic"
}

@app.route("/", methods=["GET", "POST"])
def index():
    translated_text = ""
    input_text = ""
    source_lang = "auto"
    target_lang = "hi"

    if request.method == "POST":
        input_text = request.form["text"]
        source_lang = request.form["source_lang"]
        target_lang = request.form["target_lang"]

        if input_text.strip():
            translated_text = GoogleTranslator(
                source=source_lang,
                target=target_lang
            ).translate(input_text)

    return render_template(
        "index.html",
        translated_text=translated_text,
        input_text=input_text,
        languages=languages,
        source_lang=source_lang,
        target_lang=target_lang
    )

if __name__ == "__main__":
    app.run(debug=True)