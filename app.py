import os
import json
import csv
import io
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, send_from_directory
from datetime import datetime
from werkzeug.utils import secure_filename
import fitz
from groq import Groq
from PIL import Image
import base64
from dotenv import load_dotenv

load_dotenv()

# --- Flask App Configuration & Setup ---
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
DATA_FILE = "data.json"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

client = None

def setup_groq():
    global client
    try:
        # Securely get the API key from an environment variable
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("Error: GROQ_API_KEY environment variable not set.")
            exit(1)
        client = Groq(api_key=api_key)
    except Exception as e:
        print(f"Error configuring Groq API: {e}")
        exit(1)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w") as f: json.dump([], f)

def load_data():
    try:
        with open(DATA_FILE, "r") as f: return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError): return []
def save_data(data):
    with open(DATA_FILE, "w") as f: json.dump(data, f, indent=4)

def image_to_base64(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def extract_text_with_ocr(filepath):
    filename = os.path.basename(filepath).lower()
    full_text = ""
    if filename.endswith('.pdf'):
        try:
            doc = fitz.open(filepath)
            for page in doc:
                text = page.get_text()
                full_text += text + "\n"
            if len(full_text.strip()) < 100:
                print(f"'{filename}' has minimal text, performing AI-based OCR...")
                full_text = ""
                for page in doc:
                    pix = page.get_pixmap()
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    base64_img = image_to_base64(img)
                    content = [
                        {"type": "text", "text": "Extract all the text from this image accurately. Return only the extracted text, no additional explanations."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}"}}
                    ]
                    response = client.chat.completions.create(
                        model="llama-3.2-11b-vision-preview",
                        messages=[{"role": "user", "content": content}],
                        max_tokens=4096,
                        temperature=0.0
                    )
                    ocr_text = response.choices[0].message.content.strip()
                    full_text += ocr_text + "\n"
            doc.close()
        except Exception as e:
            print(f"Error processing PDF: {e}")
            return f"Error processing PDF: {e}"
    elif filename.endswith(('.png', '.jpg', '.jpeg')):
        try:
            img = Image.open(filepath)
            base64_img = image_to_base64(img)
            content = [
                {"type": "text", "text": "Extract all the text from this image accurately. Return only the extracted text, no additional explanations."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}"}}
            ]
            response = client.chat.completions.create(
                model="llama-3.2-11b-vision-preview",
                messages=[{"role": "user", "content": content}],
                max_tokens=4096,
                temperature=0.0
            )
            full_text = response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error during Image processing: {e}")
            return f"Error during Image processing: {e}"
    elif filename.endswith('.txt'):
        with open(filepath, 'r', encoding='utf-8') as f: full_text = f.read()
    else:
        return "Unsupported file type."
    return full_text.strip()

def get_structured_data_from_groq(text_content: str, file_name: str) -> dict | None:
    prompt = f"""
You are an expert invoice parser. Analyze ONLY the text placed between the `---` delimiters below and return EXACTLY one raw JSON object that matches the required schema. No extra text, no explanation, no markdown, no comments — only the JSON object. If a field cannot be confidently extracted, use null or a reasonable default (e.g., 'Uncategorized' for category).

--- Begin extraction instructions ---
1) PRIMARY GOAL
   Extract the core invoice details from the provided text and produce a single, valid JSON object that strictly follows the schema below.

2) SCHEMA (RETURN EXACTLY THESE KEYS, IN THIS ORDER)
   - "vendor_name": string — The name of the vendor/company issuing the invoice (use "N/A" only if no vendor name is present).
   - "category": string — Infer a single category from the invoice (e.g., "Utilities", "Services", "Supplies", "Rent", "Uncategorized"). Use "Uncategorized" if inference is not confident.
   - "invoice_date": string — Invoice date normalized to ISO format YYYY-MM-DD. If no confident date found, use today's date in YYYY-MM-DD format.
   - "total_amount": number — Grand total as a float (no currency symbols). If not found, use 0.0.
   - "invoice_number": string or null — Invoice identifier (e.g., "INV-12345"). If none found, use null.

   Strict types: vendor_name and category must be strings; invoice_date must be a string in YYYY-MM-DD; total_amount must be a numeric type (float); invoice_number must be string or null.

3) EXTRACTION PRIORITIES & RULES
   - Only use text that appears in the input — do NOT hallucinate or invent values.
   - If multiple candidate totals exist, prefer values labeled (case-insensitive): "Total", "Grand Total", "Amount Due", "Balance Due", "Invoice Total". If labels are absent, prefer the largest monetary value at or near the bottom of the document.
   - Amount parsing rules: accept numbers with commas and decimals (e.g., "1,234.56", "1234.56", "₹1,234", "$1,234.56"). Strip currency symbols and thousand separators; return numeric float. Treat parentheses as negative only if clearly used for negative values; otherwise ignore parentheses.
   - Date parsing rules: recognize common formats and normalize to YYYY-MM-DD:
       - MM/DD/YYYY, M/D/YYYY (e.g., 9/5/2024)
       - DD/MM/YYYY (commonly used — choose the format that best matches other dates in the document; if ambiguous, prefer ISO-like or explicit month names)
       - Month Day, Year (e.g., September 5, 2024)
       - Day Month Year (e.g., 5 September 2024)
     If multiple dates appear, choose the one labeled "Invoice Date", "Date", or positioned near the invoice number/vendor header. If ambiguous or multiple invoices detected, parse the first invoice found.
   - Invoice number patterns: look for tokens like "Invoice #", "Invoice No", "Inv.", "Bill No", "Ref:", followed by alphanumerics. If multiple, pick the one labeled nearest to "Invoice" or the largest obvious invoice identifier.
   - Vendor name heuristics: use the largest/top-most company-style line (capitalized/company suffix like Pvt Ltd, LLC, Ltd, Inc, Co., Company) or explicit "From:" / vendor label. If none found, return "N/A".
   - Category inference: map keywords to categories (examples — Electricity, Electric, kWh → "Utilities"; Rent, Lease → "Rent"; Consulting, Professional Services → "Services"; Office supply, Stationery, Paper → "Supplies"). If no clear mapping, use "Uncategorized".
   - If the text contains multiple invoices, only extract the first invoice's fields.
   - Do not include currency in total_amount — only the numeric float.
   - Preserve numeric precision (do not round unless the invoice shows rounded values).

4) FORMATTING & VALIDATION
   - Output MUST be exactly one JSON object with the five keys specified above and nothing else (no arrays, no surrounding text).
   - Ensure valid JSON (use double quotes for keys and strings, no trailing commas).
   - Examples of allowed fallback values:
       - vendor_name: "N/A"
       - category: "Uncategorized"
       - invoice_date: "2025-09-26"  (example — today's date if not found)
       - total_amount: 0.0
       - invoice_number: null

5) DECISION LOGIC (how to choose when uncertain)
   - If a field is ambiguous or not explicit, prefer conservative defaults (null or the explicit defaults above) rather than guessing.
   - When choosing between competing candidates, prefer values that are labeled (e.g., prefixed by "Total:", "Invoice Date:", "Invoice #"), or that appear in the document footer area for totals and header area for vendor/name.
--- End extraction instructions ---

Text to analyze:
---
{text_content}
---
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are an expert invoice parser."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2048,
            temperature=0.0
        )
        cleaned_response = response.choices[0].message.content.strip()
        if cleaned_response.startswith("```json"):
            cleaned_response = cleaned_response[7:].strip()
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response[:-3].strip()
        if not cleaned_response:
            print("Groq returned an empty text response after generation.")
            return None
        return json.loads(cleaned_response)
    except Exception as e:
        print(f"An unexpected error occurred with the Groq API: {e}")
        return None

# --- Flask Routes (Now Cleaned and Corrected) ---

@app.route("/")
def home():
    return redirect(url_for("dashboard"))

@app.route("/dashboard")
def dashboard():
    data = load_data()
    bill_count = sum(1 for r in data if r["type"].lower() == "bill")
    receipt_count = sum(1 for r in data if r["type"].lower() == "receipt")
    return render_template("dashboard.html", bill_count=bill_count, receipt_count=receipt_count)

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        file_type = request.form.get("file_type")
        if not file or not file.filename:
            return redirect(request.url)
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)
        raw_text = extract_text_with_ocr(filepath)
        structured_data = None
        if raw_text and raw_text.strip() and file_type.lower() == 'bill':
            print("Extracted text successfully. Sending to Groq API...")
            structured_data = get_structured_data_from_groq(raw_text, filename)
        else:
            print("No text extracted or file is not a bill. Skipping Groq API call.")
        data = load_data()
        new_id = (max(r['id'] for r in data) + 1) if data else 1
        new_entry = {
            "id": new_id, "filename": filename, "type": file_type,
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "details": raw_text,
            "vendor_name": structured_data.get("vendor_name", "N/A") if structured_data else "N/A",
            "category": structured_data.get("category", "Uncategorized") if structured_data else "Uncategorized",
            "invoice_date": structured_data.get("invoice_date") if structured_data else datetime.now().strftime("%Y-%m-%d"),
            "total_amount": structured_data.get("total_amount", 0.0) if structured_data else 0.0,
            "invoice_number": structured_data.get("invoice_number") if structured_data else None,
        }
        data.append(new_entry)
        save_data(data)
        return redirect(url_for("list_invoices"))
    return render_template("upload.html")

@app.route("/history")
def history():
    filter_type = request.args.get("filter", "all").lower()
    data = load_data()
    if filter_type != "all":
        data = [r for r in data if r["type"].lower() == filter_type]
    sorted_data = sorted(data, key=lambda r: r["id"], reverse=True)
    return render_template("history.html", records=sorted_data, filter_type=filter_type)

@app.route("/details/<int:file_id>")
def details(file_id):
    data = load_data()
    record = next((r for r in data if r["id"] == file_id), None)
    return render_template("details.html", record=record)

@app.route('/invoices')
def list_invoices():
    data = load_data()
    invoices_data = [r for r in data if r['type'].lower() == 'bill']
    all_categories = sorted(list(set(inv.get('category') for inv in invoices_data if inv.get('category'))))
    vendor = request.args.get('vendor', '').lower()
    category = request.args.get('category', '')
    min_total = request.args.get('min_total', type=float, default=None)
    max_total = request.args.get('max_total', type=float, default=None)
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    sort_by = request.args.get('sort_by', default=None)
    sort_order = request.args.get('sort_order', default='asc')
    filtered_invoices = invoices_data
    if vendor: filtered_invoices = [inv for inv in filtered_invoices if vendor in inv.get('vendor_name', '').lower()]
    if category: filtered_invoices = [inv for inv in filtered_invoices if category == inv.get('category', '')]
    if min_total is not None: filtered_invoices = [inv for inv in filtered_invoices if inv.get('total_amount', 0.0) >= min_total]
    if max_total is not None: filtered_invoices = [inv for inv in filtered_invoices if inv.get('total_amount', 0.0) <= max_total]
    if start_date: filtered_invoices = [inv for inv in filtered_invoices if inv.get('invoice_date', '1900-01-01') >= start_date]
    if end_date: filtered_invoices = [inv for inv in filtered_invoices if inv.get('invoice_date', '2100-01-01') <= end_date]
    if sort_by == 'total_amount':
        reverse = sort_order == 'desc'
        filtered_invoices = sorted(filtered_invoices, key=lambda inv: inv.get('total_amount', 0.0), reverse=reverse)
    invoices = [[inv['id'], inv['filename'], inv.get('vendor_name', 'N/A'), inv.get('category', 'N/A'), inv.get('invoice_date', 'N/A'), inv.get('total_amount', 0.0)] for inv in filtered_invoices]
    return render_template('invoices.html', invoices=invoices, all_categories=all_categories, vendor=vendor, category=category, min_total=min_total, max_total=max_total, start_date=start_date, end_date=end_date, sort_by=sort_by, sort_order=sort_order)

@app.route('/edit_invoice/<int:id>', methods=['GET', 'POST'])
def edit_invoice(id):
    data = load_data()
    invoice_record = next((r for r in data if r['id'] == id), None)
    if not invoice_record: return "Invoice not found", 404
    if request.method == 'POST':
        for i, record in enumerate(data):
            if record['id'] == id:
                data[i]['vendor_name'] = request.form['vendor_name']
                data[i]['category'] = request.form['category']
                data[i]['invoice_date'] = request.form['invoice_date']
                data[i]['total_amount'] = float(request.form['total_amount'])
                break
        save_data(data)
        return redirect(url_for('list_invoices'))
    invoice_tuple = (invoice_record['id'], invoice_record['filename'], invoice_record.get('vendor_name'), invoice_record.get('category'), invoice_record.get('invoice_date'), invoice_record.get('total_amount'))
    return render_template('edit_invoice.html', invoice=invoice_tuple)

@app.route('/delete_invoice/<int:id>', methods=['POST'])
def delete_invoice(id):
    data = load_data()
    updated_data = [record for record in data if record['id'] != id]
    save_data(updated_data)
    return redirect(url_for('list_invoices'))

@app.route('/analytics')
def analytics():
    data = load_data()
    invoices = [r for r in data if r['type'].lower() == 'bill']
    category_totals = {}
    for inv in invoices:
        category = inv.get('category', 'Uncategorized')
        amount = inv.get('total_amount', 0.0)
        category_totals[category] = category_totals.get(category, 0) + amount
    category_data = list(category_totals.items())
    date_totals = {}
    for inv in invoices:
        date = inv.get('invoice_date', '')
        if date:
            amount = inv.get('total_amount', 0.0)
            date_totals[date] = date_totals.get(date, 0) + amount
    sorted_date_data = sorted(date_totals.items())
    return render_template('analytics.html', category_data=category_data, date_data=sorted_date_data)

def get_filtered_invoices():
    data = load_data()
    invoices_data = [r for r in data if r['type'].lower() == 'bill']
    vendor = request.args.get('vendor', '').lower()
    category = request.args.get('category', '')
    min_total = request.args.get('min_total', type=float, default=None)
    max_total = request.args.get('max_total', type=float, default=None)
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    if vendor: invoices_data = [inv for inv in invoices_data if vendor in inv.get('vendor_name', '').lower()]
    if category: invoices_data = [inv for inv in invoices_data if category == inv.get('category', '')]
    if min_total is not None: invoices_data = [inv for inv in invoices_data if inv.get('total_amount', 0.0) >= min_total]
    if max_total is not None: invoices_data = [inv for inv in invoices_data if inv.get('total_amount', 0.0) <= max_total]
    if start_date: invoices_data = [inv for inv in invoices_data if inv.get('invoice_date', '1900-01-01') >= start_date]
    if end_date: invoices_data = [inv for inv in invoices_data if inv.get('invoice_date', '2100-01-01') <= end_date]
    return invoices_data

@app.route('/download/csv')
def download_csv():
    invoices_data = get_filtered_invoices()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID', 'Filename', 'Vendor', 'Category', 'Date', 'Total Amount'])
    for inv in invoices_data:
        writer.writerow([inv.get(key) for key in ['id', 'filename', 'vendor_name', 'category', 'invoice_date', 'total_amount']])
    return Response(output.getvalue(), mimetype="text/csv", headers={"Content-disposition": "attachment; filename=invoices.csv"})

@app.route('/download/json')
def download_json():
    invoices_data = get_filtered_invoices()
    return jsonify(invoices_data)

@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    setup_groq()
    app.run(debug=True)