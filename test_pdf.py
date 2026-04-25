import os
from flask import Flask, render_template, request, jsonify
import boto3
import json
import fitz
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

os.makedirs('uploads', exist_ok=True)

bedrock = boto3.client(
    service_name='bedrock-runtime', 
    region_name='us-west-2',
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    aws_session_token=os.getenv("AWS_SESSION_TOKEN")
)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/translate', methods=['POST'])
def process_text():
    try: 
        pdf_file = request.files['pdf_document']
        start_page = int(request.form['start_page'])
        end_page = int(request.form['end_page'])
        target_language = request.form['target_language']

        filepath = os.path.join('uploads', pdf_file.filename)
        pdf_file.save(filepath)

        document = fitz.open(filepath)
        extracted_text = ""

        for page_num in range(start_page - 1, end_page):
            if page_num < len(document):
                extracted_text += document[page_num].get_text().replace('\n', ' ')

        os.remove(filepath)

        my_prompt = f"""You are an expert technical study assistant. I am going to give you a text from a security manual. 

DO NOT translate the entire text word-for-word. Instead, extract the most important core concepts from the text and create a bilingual glossary.

You must format your response EXACTLY like this list, with no extra introductory text:
- **[Core Concept Name in English]**: [Clear, concise explanation of what this concept is, written in {target_language}]
Here is the text to analyze:
<text>
{extracted_text}
</text>
"""

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 3000,
            "messages": [{"role": "user", "content": my_prompt}]
        })

        response = bedrock.invoke_model(
            modelId='anthropic.claude-3-haiku-20240307-v1:0', 
            body=body
        )
        response_body = json.loads(response.get('body').read())
        ai_answer = response_body.get('content')[0].get('text')
        
        return jsonify({"success": True, "translation": ai_answer})

    except Exception as e:
        return jsonify({"success": False, "error_message": str(e)})

if __name__ == '__main__':
    app.run(debug=True)