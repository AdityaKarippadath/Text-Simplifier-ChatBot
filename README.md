# Text Simplifier ChatBot

A simple **text simplification system** using a fine-tuned T5 model with a FastAPI backend and Streamlit frontend.

---

## Features

- Simplify complex English text automatically.
- Provides a REST API using **FastAPI** (`POST /simplify`).
- Interactive web interface using **Streamlit**.
- Uses a **fine-tuned T5 model** (`t5_small_simplifier`) for text simplification.

---

## Folder Structure

Text-Simplifier-ChatBot/
├── t5_small_simplifier/ # Fine-tuned T5 model folder
├── main.py # FastAPI app
├── streamlit_app.py # Streamlit frontend
├── simplifier.py # simplify(text) function
├── fastapi_t5.py # Alternative FastAPI implementation
├── evaluate_model.py # Model evaluation script
├── ProjectNlp.ipynb # Project notebook
├── test_output.ipynb # Output notebook
└── README.md # Project documentation

yaml
Copy code

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/AdityaKarippadath/Text-Simplifier-ChatBot.git
cd Text-Simplifier-ChatBot
Create a virtual environment and activate it:

bash
Copy code
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
Install dependencies:

bash
Copy code
pip install -r requirements.txt
If requirements.txt is not included, install manually:

bash
Copy code
pip install fastapi uvicorn streamlit transformers torch
Running the API
Start the FastAPI server:

bash
Copy code
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
Visit Swagger UI: http://127.0.0.1:8000/docs

Running the Streamlit Frontend
Open a new terminal and run:

bash
Copy code
streamlit run streamlit_app.py
The web interface will open in your default browser.

Enter complex text and click Simplify to get simplified text.

API Usage
Endpoint: POST /simplify
Input JSON:

json
Copy code
{
  "text": "Your complex sentence here."
}
Output JSON:

json
Copy code
{
  "simplified": "Simplified version of your text."
}
Notes
Make sure t5_small_simplifier/ folder is present in the repository; it contains the fine-tuned T5 model.

The API and Streamlit frontend can run simultaneously in separate terminals.
