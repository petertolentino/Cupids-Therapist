# Cupid's Therapist

An AI-powered "red-flag" detector built in Python to help analyze relationship messages, dating profiles, or conversations for potential warning signs and communication patterns.

> **Disclaimer:** Cupid's Therapist is an AI experimentation and analysis tool, not a substitute for licensed therapy, relationship counseling, or crisis support.

## Overview

Cupid's Therapist takes text input and uses AI to flag potential communication red flags, tone issues, or unhealthy patterns, giving users a clearer perspective on what might be going on in a conversation.

## Project Structure

```text
Cupids-Therapist/
├── app.py          # Main application entry point
├── utils/          # Helper modules and AI/text-processing utilities
└── README.md       # Project documentation
```

## Getting Started

### Prerequisites

- Python 3.10+
- Any required API keys (e.g., for your LLM or NLP provider)

### Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/petertolentino/Cupids-Therapist.git](https://github.com/petertolentino/Cupids-Therapist.git)
   cd Cupids-Therapist
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(If you haven't generated a `requirements.txt` yet, install your packages directly or run `pip freeze > requirements.txt`.)*

3. Configure environment variables:
   Create a `.env` file in the root directory and add any required keys:
   ```env
   # Example
   OPENAI_API_KEY=your_api_key_here
   ```

### Running the App

Start the application from the project root:

```bash
python app.py
```

## Features

- **Red-Flag Detection:** Highlights concerning phrases, boundary issues, or questionable patterns in text.
- **Modular Utilities:** Separates core app logic (`app.py`) from supporting helpers inside `utils/`.

## Contributors

- **Peter Tolentino** ([@petertolentino](https://github.com/petertolentino))
- **Alejandro Hernandez** ([@Alex060205](https://github.com/Alex060205))
- **Madison Levy** ([@mpleafy](https://github.com/mpleafy))

## License

