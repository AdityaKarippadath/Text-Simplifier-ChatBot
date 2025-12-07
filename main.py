from fastapi import FastAPI
from pydantic import BaseModel

# Import simplify() from your file
from simplifier import simplify

app = FastAPI(title="Text Simplification API")

class SimplifyRequest(BaseModel):
    text: str

class SimplifyResponse(BaseModel):
    simplified: str

@app.post("/simplify", response_model=SimplifyResponse)
def simplify_endpoint(request: SimplifyRequest):
    result = simplify(request.text)
    return {"simplified": result}
