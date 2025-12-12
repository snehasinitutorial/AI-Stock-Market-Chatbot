# backend/app.py
import os, traceback, json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import yfinance as yf
from adapters.alpaca_adapter import AlpacaAdapter
from utils.parser import parse_order_text
from utils.sentiment import get_sentiment
from utils.indicators import compute_indicators
from models.predictor import predict_next_price
from models import predictor as predictor_module  # ensures model code accessible

# load env
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "..", "frontend"))
CORS(app)
alpaca = AlpacaAdapter()

# in-memory pending orders for demo (persist in DB in prod)
PENDING = {}

# Health
@app.route("/api/health")
def health():
    return jsonify({"status":"ok"})

# Price + indicators endpoint (safe JSON)
@app.route("/api/price/<ticker>")
def price(ticker):
    try:
        period = request.args.get("period","1mo")
        interval = request.args.get("interval","1d")
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data is None or data.empty:
            return jsonify({"error":"No data for ticker"}), 404
        # flatten multiindex columns
        if hasattr(data.columns, "levels"):
            data.columns = ['_'.join(map(str,c)).strip() for c in data.columns.values]
        df = data.reset_index()
        if "Date" in df.columns:
            df["Date"] = df["Date"].astype(str)
        # sanitize: convert numpy to python
        df = df.applymap(lambda x: x.item() if hasattr(x,"item") else x)
        records = df.tail(200).to_dict(orient="records")
        indicators = compute_indicators(data)
        return jsonify({"ticker": ticker, "data": records, "indicators": indicators})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error":str(e)}),500

# News + sentiment
@app.route("/api/news/<ticker>")
def news(ticker):
    q = request.args.get("q", ticker)
    # For simplicity demo: use yfinance news if available or return placeholder
    return jsonify({"message":"news endpoint (demo)", "query": q})

# Parse order (returns pending id and summary)
@app.route("/api/parse_order", methods=["POST"])
def parse_order():
    body = request.json or {}
    text = body.get("text","")
    parsed = parse_order_text(text)
    if not parsed:
        return jsonify({"ok":False, "error":"Could not parse order. Use 'buy 10 AAPL'."}),400
    # basic risk check (qty)
    max_qty = int(os.getenv("MAX_QTY_PER_ORDER","100"))
    if parsed["qty"] <= 0 or parsed["qty"] > max_qty:
        return jsonify({"ok":False, "error":f"Quantity must be 1..{max_qty}"}),400
    # estimate cost
    last = None
    try:
        last = alpaca.get_last_price(parsed["symbol"]) or None
    except Exception:
        last = None
    pending_id = str(len(PENDING)+1)
    summary = {"id": pending_id, "symbol": parsed["symbol"], "qty": parsed["qty"],
               "action": parsed["action"], "estimated_cost": round(parsed["qty"]*last,2) if last else None}
    PENDING[pending_id] = parsed
    return jsonify({"ok":True, "summary":summary})

# Confirm order
@app.route("/api/confirm_order", methods=["POST"])
def confirm_order():
    body = request.json or {}
    pid = str(body.get("id"))
    confirm = body.get("confirm", False)
    if pid not in PENDING:
        return jsonify({"ok":False, "error":"No such pending order"}),400
    if not confirm:
        del PENDING[pid]
        return jsonify({"ok":True,"status":"cancelled"})
    order = PENDING.pop(pid)
    # place via alpaca adapter
    try:
        resp = alpaca.place_market_order(order["symbol"], order["qty"], side=order["action"])
        return jsonify({"ok":True, "execution": resp})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"ok":False, "error":str(e)}),500

# Predictor endpoint (uses local model or fallback)
@app.route("/api/predict/<ticker>", methods=["GET"])
def predict(ticker):
    # fetch history
    df = yf.download(ticker, period="6mo", interval="1d", progress=False)
    if df is None or df.empty:
        return jsonify({"error":"no data"}),404
    res = predict_next_price(ticker, df)
    return jsonify(res)

# Serve frontend
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve(path):
    if path != "" and os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
