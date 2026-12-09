
import os
import re
import sqlite3

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Please configure OPENAI_API_KEY in .env")

client = OpenAI(api_key=api_key)
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

app = FastAPI(title="AI Customer Support")
DB = "orders.db"


# 1. Create sample database
def setup_database():
    conn = sqlite3.connect(DB)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_name TEXT,
            product TEXT,
            status TEXT,
            expected_delivery TEXT,
            refund_status TEXT
        )
    """)

    samples = [
        ("12345", "Rahul", "Nike Shoes",
         "Out for delivery", "Today", "Not applicable"),

        ("23456", "Priya", "Blue Dress",
         "Delivered", "Yesterday", "Not applicable"),

        ("34567", "Amit", "Smart Watch",
         "Cancelled", "Cancelled", "Refund processing")
    ]

    conn.executemany("""
        INSERT OR IGNORE INTO orders
        VALUES (?, ?, ?, ?, ?, ?)
    """, samples)

    conn.commit()
    conn.close()


setup_database()


# 2. Fetch order information
def get_order(order_id):
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row

    row = conn.execute(
        "SELECT * FROM orders WHERE order_id = ?",
        (order_id,)
    ).fetchone()

    conn.close()

    return dict(row) if row else None


# 3. Request structure
class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


# 4. AI instructions
SYSTEM_PROMPT = """
You are an AI customer support agent for an Indian
online fashion and lifestyle shopping company.

You can speak English, Hindi and Telugu.

Rules:
1. Reply in the language the customer uses.
2. Be polite, natural and friendly.
3. Keep voice responses short and clear.
4. Use only the order information provided by the backend.
5. Never invent order status, refunds or delivery dates.
6. If the order ID is missing, ask for it.
7. If an order is not found, explain that politely.
8. Do not claim that a cancellation or refund has
   actually been completed.
9. For sensitive or complicated issues, offer a human agent.
10. You are an AI assistant. Do not pretend to be human.
"""


# 5. Customer support API
@app.post("/chat")
def chat(data: ChatRequest):

    message = data.message.strip()

    if not message or len(message) > 2000:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid message."
        )

    if len(data.history) > 12:
        raise HTTPException(
            status_code=400,
            detail="Conversation history is too long."
        )

    order_id = None
    match = re.search(
        r"\b(?:ORD[- ]?)?(\d{5})\b",
        message,
        re.IGNORECASE
    )

    if match:
        order_id = match.group(1)

    order = get_order(order_id) if order_id else None

    if order:
        context = f"Verified demo order record: {order}"
    elif order_id:
        context = (
            f"No order was found for ID {order_id}. "
            "Do not make up order details."
        )
    else:
        context = (
            "No order ID was supplied. Ask the customer "
            "for their order ID if order information is needed."
        )

    history = []

    for item in data.history[-10:]:
        if item.get("role") in ("user", "assistant"):
            content = str(item.get("content", ""))[:2000]
            history.append({
                "role": item["role"],
                "content": content
            })

    history.append({
        "role": "user",
        "content": (
            f"Customer message: {message}\n\n"
            f"Backend information: {context}"
        )
    })

    try:
        response = client.responses.create(
            model=MODEL,
            instructions=SYSTEM_PROMPT,
            input=history
        )

        return {
            "reply": response.output_text,
            "order": order
        }

    except Exception as error:
        print("OpenAI error:", error)
        raise HTTPException(
            status_code=502,
            detail="AI service is temporarily unavailable."
        )


# 6. Serve the web application
app.mount(
    "/",
    StaticFiles(directory="static", html=True),
    name="static"
)
