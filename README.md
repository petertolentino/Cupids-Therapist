# Cupid's Therapist 💘

A Streamlit app that scans relationship messages, dating-app chats, or chat screenshots for potential red flags such as manipulation, gaslighting, and controlling behavior.

> **Disclaimer:** Cupid's Therapist is an AI experimentation and analysis tool. It is not a substitute for licensed therapy, relationship counseling, or crisis support. Its output can be wrong in both directions, so treat it as a conversation starter and trust your own judgment. If you feel unsafe, contact local emergency services or a domestic-violence support line in your area.

## What it does

You type or paste a message, or upload screenshots of a conversation. The app:

1. Reads any text out of uploaded screenshots using OCR.
2. Scores the text against six red-flag categories.
3. Shows an overall verdict (🚩 Red Flag or ✅ Looks Safe), the highest score, a table of all category scores, and the top three flags.

### Categories

| Category | What it looks for |
| --- | --- |
| Emotionally Manipulative Behavior | Using guilt, fear, or insecurity to influence someone |
| Gaslighting or Reality Distortion | Making someone doubt their memory, perception, or feelings |
| Verbal Abuse or Insults | Belittling, demeaning, or shaming language |
| Love Bombing or Excessive Reassurance | Excessive affection or reassurance to create attachment |
| Blame Shifting Responsibility | Deflecting responsibility onto others |
| Controlling or Possessive Behavior | Monitoring, restricting, or isolating someone |

## Getting started

### Prerequisites

- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed and available on your `PATH` (needed for screenshots):
  - macOS: `brew install tesseract`
  - Ubuntu/Debian: `sudo apt install tesseract-ocr`
  - Windows: install from the [UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki) and add the install folder to your `PATH`
- Disk space and internet access on first run: the classifier model is downloaded from Hugging Face and can be over a gigabyte.

No API keys are needed. All analysis runs locally.

### Installation

```bash
git clone https://github.com/petertolentino/Cupids-Therapist.git
cd Cupids-Therapist

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install streamlit pandas numpy torch transformers sentencepiece pytesseract pillow opencv-python
```

There is no `requirements.txt` yet. The list above covers the imports used by `app.py` and `utils/`. If the model fails to load with a tokenizer error, install `protobuf` as well.

### Running the app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Using the app

- **Text:** Type or paste into the chat box at the bottom (max 500 characters per message).
- **Screenshots:** Attach one or more JPG/PNG images using the chat box's attachment control. Text and images in the same message are combined and analyzed together.
- **Threshold slider (sidebar):** Default is 0.3. A message is flagged if any category score is at or above the threshold. Lower is more sensitive, higher is stricter.
- **Results (sidebar):** Appear after you submit a message and show the verdict, the highest flag score, all category scores, and the top three flags.

Each submission is analyzed on its own. Earlier messages in the chat history are displayed but not included in the analysis.

## How it works

**OCR (`utils/text_extractor.py`).** Screenshots are converted to grayscale, contrast-boosted, denoised, and thresholded (Otsu) to make text stand out, then passed to Tesseract.

**Detection (`utils/detector.py`).**

1. The text is split into clauses on periods, commas, and semicolons.
2. A zero-shot classifier (`MoritzLaurer/deberta-v3-large-zeroshot-v2.0`) rates how well each clause matches each category definition. Four sentence templates are used per category (for example, "This message shows signs of ...") and the scores are averaged.
3. If certain keyword patterns appear (for example "you're imagining" or "stupid"), that category's score is raised to at least 0.2.
4. If any category's score reaches the threshold, the message is marked as a red flag.

**UI (`app.py`).** A Streamlit chat interface that handles input, shows history, calls the OCR and detector, and renders the results in the sidebar. The chat reply is currently a fixed message, either a red-flag alert or an "under the threshold" notice.

## Project structure

```text
Cupids-Therapist/
├── app.py                    # Streamlit app: UI, input handling, results display
├── utils/
│   ├── detector.py           # RedFlagDetector: zero-shot scoring + keyword boosts
│   ├── text_extractor.py     # TextExtractor: screenshot preprocessing + OCR
│   └── try_fix.py            # Standalone alternate prototype (not used by app.py)
├── LICENSE
└── README.md
```

`utils/try_fix.py` is a separate Streamlit app from an earlier experiment. It uses a toxicity model (`unitary/toxic-bert`) plus regex rules, and has its own layout and example buttons. It also hardcodes a Windows Tesseract path. You can run it on its own with `streamlit run utils/try_fix.py`, but the main app does not import it.

## Known limitations

- **Slow analysis.** The model is reloaded for every message and the classifier is called many times per message, so each analysis can take a while, especially on CPU.
- **Scores are not calibrated.** They are averages of zero-shot model outputs, not probabilities, and the default threshold of 0.3 is a rough starting point. The "Confidence" label in the sidebar actually shows the highest category score.
- **Averaging can hide a single bad line** in a longer message.
- **No speaker information.** Pasted text and OCR output do not say who wrote what, so a user's own messages are analyzed along with the other person's.
- **No negation or context handling.** Phrases like "I would never call you stupid" can still trigger keyword boosts, and a single message cannot show patterns over time (love bombing, for example).
- **OCR quality varies** with screenshot resolution, theme (dark mode in particular), and layout.
- **Privacy.** Nothing is sent to an external service, but the app prints the analyzed text to the console. Avoid running it with sensitive conversations on shared machines.

## Contributors

- **Peter Tolentino** ([@petertolentino](https://github.com/petertolentino))
- **Alejandro Hernandez** ([@Alex060205](https://github.com/Alex060205))
- **Madison Levy** ([@mpleafy](https://github.com/mpleafy))

## License

See the [LICENSE](LICENSE) file.
