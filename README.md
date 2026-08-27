# DTuning

DTuning is a research assistant that routes queries between real-time web searches and uploaded documents (PDF, DOCX, TXT) to generate cited research reports.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables in a `.env` file:
```env
GROQ_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

3. Run the application:
```bash
uvicorn main:app --reload
```

The application will be available at `http://localhost:8000`.
