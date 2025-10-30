from flask import Flask, request, redirect, url_for, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import numpy as np
import os
from werkzeug.utils import secure_filename
from pathlib import Path
from PIL import Image
import requests
import uuid
from io import BytesIO

app = Flask(__name__)
# --- Configuration ---
MODEL_PATH = "/content/drive/MyDrive/EfficientNetB0_ODIR_OfflineAug.h5"
UPLOAD_DIR = "/content/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
# CONFIDENCE THRESHOLD is back to check if the image is a valid fundus image.
CONF_THRESHOLD = 0.45

# --- Load model ---
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    print(f"*** ERROR: Could not load model from {MODEL_PATH} ***")
    print(f"*** SOLUTION: Make sure the file exists and Google Drive is mounted. Error: {e} ***")
    model = None

# --- Class labels (exact order used in training) ---
class_labels = ['Retinal Vein Occlusion', 'ageDegeneration', 'cataract', 'diabetes', 'myopia', 'normal']

# --- Helpers ---
def preprocess_for_model(img_path_or_data, img_size=224):
    """Load and preprocess image for EfficientNet, handles both file path and BytesIO data (from URL)"""
    if isinstance(img_path_or_data, str):
        img = Image.open(img_path_or_data).convert("RGB")
    else:
        img = Image.open(img_path_or_data).convert("RGB")

    img = img.resize((img_size, img_size))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

def predict_topk(x, k=3):
    if model is None:
        raise ValueError("Model not loaded. Check MODEL_PATH and Google Drive mount.")
    preds = model.predict(x)[0]
    top_idx = preds.argsort()[::-1][:k]
    return [(class_labels[i], float(preds[i])) for i in top_idx]

def invalid_input_error(message, title):
    """Helper function to return the custom error page with dynamic message."""
    return f"""
    <!doctype html>
    <html><head><title>{title}</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      body{{font-family:Segoe UI,Arial;background:linear-gradient(135deg,#ff5f6d,#ffc371);color:#222;margin:0;padding:30px;}}
      .card{{background:white;padding:24px;border-radius:12px;max-width:720px;margin:0 auto;}}
      h2{{color:#b30000;}}
      a.btn{{display:inline-block;margin-top:14px;padding:10px 16px;border-radius:8px;background:#0072ff;color:white;text-decoration:none;font-weight:600;}}
    </style></head>
    <body>
      <div class="card">
        <h2>⚠️ {title}</h2>
        <p>{message}</p>
        <a href="/" class="btn">Try Again</a>
      </div>
    </body></html>
    """

# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    if model is None:
        return """
        <h1 style='color: red;'>CRITICAL ERROR: Model Not Found</h1>
        <p>The application failed to load the model file at: <code>/content/drive/MyDrive/EfficientNetB0_ODIR_OfflineAug.h5</code></p>
        <p><strong>Please ensure:</strong></p>
        <ul>
            <li>Google Drive is mounted.</li>
            <li>The file path is 100% correct.</li>
        </ul>
        """
    return '''
    <!doctype html>
    <html>
    <head>
      <title>Retina Disease Classifier</title>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <style>
        body { font-family: "Segoe UI", Arial, sans-serif; background-color: #f0f8ff; color:#fff; margin:0; padding:40px; }
        .card {
            background: rgba(0,0,0,0.7);
            padding:30px;
            border-radius:12px;
            max-width:720px;
            margin: 0 auto;
            box-shadow: 0 8px 30px rgba(0,0,0,0.4);
            border: 3px dashed transparent;
            transition: all 0.2s ease;
        }

        .card.dragover {
            border-color: #00c6ff;
            box-shadow: 0 8px 50px rgba(0,198,255,0.6);
            transform: scale(1.02);
        }

        h1 { margin-top:0; }

        .upload-section { margin-top: 20px; text-align: center; }
        .upload-controls {
          display: flex;
          gap: 20px;
          align-items: center;
          justify-content: center;
          margin-bottom: 15px;
          flex-wrap: wrap;
        }
        .url-input-group { width: 100%; max-width: 450px; margin: 15px auto 0; text-align: left; }
        .url-input-group input[type="text"] {
            width: 100%;
            padding: 10px;
            border-radius: 6px;
            border: 1px solid #ccc;
            box-sizing: border-box;
            color: #333;
        }

        #file-name { color:#7cfc00; margin-left:8px; font-weight: 500; }
        #url-error { color: #ff5f6d; margin-top: 5px; font-weight: bold; display: none; }

        label.button {
          background: linear-gradient(90deg,#00c6ff,#0072ff);
          padding:12px 18px;
          border-radius:8px;
          color:#fff;
          cursor:pointer;
          font-weight:600;
          white-space: nowrap;
        }
        input[type=file] { display:none; }

        button.predict {
          background:#fff;
          color:#0b3b66;
          padding:12px 18px;
          border-radius:8px;
          border:none;
          cursor:pointer;
          font-weight:600;
          white-space: nowrap;
        }
        .note { color:#d0e8ff; margin-top:12px; font-size:14px; text-align:center; }

        /* Added class for the bolded text */
        .highlight-text {
            color: #fff; /* Ensure it stands out against the dark background */
            font-weight: 900;
        }

        @media (max-width:600px){
          .card{padding:18px;}
          .upload-controls{ flex-direction:column; align-items:stretch; gap: 10px; }
        }
      </style>
      <script>
        // Array of common image extensions for validation
        const IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'];

        // SCRIPT TO HANDLE FILE NAME AND CLEAR OTHER INPUT
        function setFileName(input){
          var fileInput = document.getElementById('file');
          var urlInput = document.getElementById('image_url');
          var nameDisplay = document.getElementById('file-name');
          var urlError = document.getElementById('url-error');

          // Hide URL error message initially
          urlError.style.display = 'none';

          if (input.id === 'file') {
            // File chosen: display name, clear URL field
            var fn = fileInput.files[0] ? fileInput.files[0].name : 'No file chosen';
            nameDisplay.innerText = fn;
            if(fileInput.files[0]) {
                urlInput.value = "";
            }
          } else if (input.id === 'image_url') {
            // URL entered: clear file input, update name display
            if(urlInput.value.trim() !== "") {
                fileInput.value = ""; // Clear file input
                nameDisplay.innerText = "Image URL ready for prediction.";
            } else {
                nameDisplay.innerText = fileInput.files[0] ? fileInput.files[0].name : 'No file chosen';
            }
          }
        }

        // VALIDATION FUNCTION
        function validateAndSubmit(event) {
            var urlInput = document.getElementById('image_url');
            var fileInput = document.getElementById('file');
            var urlError = document.getElementById('url-error');

            urlError.style.display = 'none';

            // Check if URL is provided and file is NOT provided
            if (urlInput.value.trim() !== "" && fileInput.files.length === 0) {
                const url = urlInput.value.trim().toLowerCase();

                // Simple check to see if the URL contains a common image extension
                const isImageLink = IMAGE_EXTENSIONS.some(ext => url.includes(ext));

                if (!isImageLink) {
                    urlError.innerText = "⚠️ Error: URL must be a direct link to an image file (.jpg, .png, etc.).";
                    urlError.style.display = 'block';
                    event.preventDefault(); // Stop the form submission
                    return false;
                }
            }

            // Final check: if no file and no URL, prevent submission
            if (urlInput.value.trim() === "" && fileInput.files.length === 0) {
                 urlError.innerText = "⚠️ Error: Please upload a file or provide a URL.";
                 urlError.style.display = 'block';
                 event.preventDefault();
                 return false;
            }

            return true; // Proceed with submission
        }

        // SCRIPT FOR DRAG AND DROP
        document.addEventListener('DOMContentLoaded', (event) => {
            let dropArea = document.querySelector('.card');
            let form = document.querySelector('form');

            // Attach validation to the form's submit event
            form.addEventListener('submit', validateAndSubmit);

            // Prevent default drag behaviors
            ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
                dropArea.addEventListener(eventName, preventDefaults, false);
                document.body.addEventListener(eventName, preventDefaults, false);
            });

            // Highlight drop area when item is dragged over it
            ['dragenter', 'dragover'].forEach(eventName => {
                dropArea.addEventListener(eventName, () => dropArea.classList.add('dragover'), false);
            });

            ['dragleave', 'drop'].forEach(eventName => {
                dropArea.addEventListener(eventName, () => dropArea.classList.remove('dragover'), false);
            });

            // Handle dropped files
            dropArea.addEventListener('drop', handleDrop, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        function handleDrop(e) {
            let dataTransfer = e.dataTransfer;
            let url = dataTransfer.getData('text/uri-list');

            if (url) {
                let urlInput = document.getElementById('image_url');
                urlInput.value = url;
                setFileName(urlInput);

                // Validation will run on button click

            } else {
                let fileInput = document.getElementById('file');
                if (dataTransfer.files.length > 0) {
                    fileInput.files = dataTransfer.files;
                    setFileName(fileInput);
                } else {
                    let textData = dataTransfer.getData('text/plain');
                    if (textData && (textData.startsWith('http://') || textData.startsWith('https://'))) {
                         let urlInput = document.getElementById('image_url');
                         urlInput.value = textData;
                         setFileName(urlInput);
                    } else {
                         document.getElementById('file-name').innerText = "Drop failed. Please drop an image file or an image from a website.";
                    }
                }
            }
        }
      </script>
    </head>
    <body>
      <div class="card"> <h1 style="text-align:center;">🩺 Retina Disease Classifier</h1>

        <p class="note"><strong class="highlight-text">Drag & Drop an image here</strong>, upload a file, or paste a link below.</p>

        <form action="/predict" method="post" enctype="multipart/form-data">
            <div class="upload-section">

                <div class="upload-controls">
                    <label class="button" for="file">📁 Choose File</label>
                    <input id="file" type="file" name="file" onchange="setFileName(this)">

                    <span id="file-name">No file chosen</span>

                    <button type="submit" class="predict">🔍 Predict</button>
                </div>

                <div class="url-input-group">
                    <p style="color:#ddd; margin-bottom: 5px; font-size: 14px; text-align: center;">OR paste a direct image URL (e.g., ending in .jpg, .png)</p>
                    <input type="text" id="image_url" name="image_url" placeholder="Paste image URL here..." onkeyup="setFileName(this)">
                    <p id="url-error"></p>
                </div>

            </div>
        </form>

      </div>
    </body>
    </html>
    '''
@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model not loaded. Check server logs.", 500

    url = request.form.get('image_url')
    file = request.files.get('file')

    # --- INPUT VALIDATION AND PREPARATION ---
    filename = None
    save_path = None

    if url and url.strip():
        # Case 1: URL was provided (either pasted or Dragged)

        # ADDED USER-AGENT HEADER TO MIMIC A BROWSER FOR SECURITY/HOTLINKING CHECK
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

        try:
            # Pass the headers to the request
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()

            image_data = BytesIO(response.content)

            # --- START OF IMAGE IDENTIFICATION ---
            try:
                img = Image.open(image_data)
                img_format = img.format
            except Image.UnidentifiedImageError:
                 raise ValueError("Could not identify the file as a valid image format (PNG, JPEG, etc.). The link may lead to a webpage, not the image file.")
            # --- END OF IMAGE IDENTIFICATION ---

            filename = f"url_image_{uuid.uuid4()}.jpg"
            save_path = os.path.join(UPLOAD_DIR, filename)

            # Reset BytesIO pointer to start for saving and then for model preprocessing
            image_data.seek(0)
            with Image.open(image_data) as img:
                 img.save(save_path, 'JPEG')

            image_data.seek(0)
            x = preprocess_for_model(image_data, img_size=224)

        except requests.exceptions.RequestException as e:
            return invalid_input_error(f"Error downloading image from URL. Check URL or network: {e}", "URL Download Error")
        except (IOError, Image.UnidentifiedImageError, ValueError) as e:
            return invalid_input_error(f"Downloaded file is not a valid image: {e}", "Invalid Image Format")
        except Exception as e:
            return invalid_input_error(f"An unexpected error occurred during URL processing: {e}", "Processing Error")

    elif file and file.filename:
        # Case 2: Local file was provided
        try:
            filename = secure_filename(file.filename)
            save_path = os.path.join(UPLOAD_DIR, filename)
            file.save(save_path)
            x = preprocess_for_model(save_path, img_size=224)
        except Exception as e:
            print(f"Error during local file processing or prediction: {e}")
            return invalid_input_error("The uploaded file could not be processed. It may be corrupted or not a valid image file.", "File Processing Error")

    else:
        # Case 3: No input provided
        return invalid_input_error("You must upload a file OR provide an image URL.", "No Input Provided")

    # --- PREDICTION ---
    try:
        top3 = predict_topk(x, k=3)
        top1_label, top1_prob = top3[0][0], top3[0][1]
    except Exception as e:
        return invalid_input_error(f"Prediction failed: {e}", "Prediction Error")

    # --- RESULT DISPLAY ---

    # Low confidence result page:
    if top1_prob < CONF_THRESHOLD:
        return f"""
        <!doctype html>
        <html>
        <head>
          <title>Low Confidence</title>
          <meta name="viewport" content="width=device-width, initial-scale=1">
          <style>
            body{{font-family:Segoe UI,Arial;background-color:#f0f8ff;color:#222;margin:0;padding:30px;}}
            .card{{background:white;padding:24px;border-radius:12px;max-width:720px;margin:0 auto;box-shadow:0 8px 30px rgba(0,0,0,0.15);}}
            h2{{ margin:0 0 8px 0;color:#b30000; }}
            .preview{{max-width:300px;margin-top:12px;border-radius:8px;}}
            .pred-list{{margin-top:16px;}}
            .btn{{display:inline-block;margin-top:14px;padding:10px 16px;border-radius:8px;background:#0072ff;color:white;text-decoration:none;font-weight:600;}}
            .btn-secondary{{background:#eee;color:#333;}}
            p.note{{color:#444}}
          </style>
        </head>
        <body>
          <div class="card">
            <h2>⚠️ Low confidence — model uncertain</h2>
            <p class="note">Top prediction confidence is <strong>{top1_prob*100:.1f}%</strong>. **The uploaded file does not appear to be a clear retinal fundus image. Please ensure you upload a retina image only.**</p>
            <img class="preview" src="/uploads/{filename}" alt="uploaded preview">
            <div class="pred-list">
              <h3>Top predictions (Low Confidence)</h3>
              <ol>
                <li>{top3[0][0]} — {top3[0][1]*100:.2f}%</li>
                <li>{top3[1][0]} — {top3[1][1]*100:.2f}%</li>
                <li>{top3[2][0]} — {top3[2][1]*100:.2f}%</li>
              </ol>
            </div>

            <a href="/" class="btn">Upload Another Image</a>
            <p style="margin-top:12px;color:#666;font-size:13px;">(The model's prediction confidence is too low to be reliable.)</p>
          </div>
        </body>
        </html>
        """

    # Normal high-confidence result page:
    return f"""
    <!doctype html>
    <html>
    <head>
      <title>Prediction Result</title>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <style>
        body{{font-family:Segoe UI,Arial;background-color:#f0f8ff;color:#333;margin:0;padding:30px;}}
        .card{{background:linear-gradient(135deg,#43cea2,#185a9d);padding:24px;border-radius:12px;max-width:720px;margin:0 auto;box-shadow:0 8px 30px rgba(0,0,0,0.25);}}
        img.preview{{max-width:280px;border-radius:8px;border:3px solid rgba(255,255,255,0.08);}}
        .bar{{width:80%;height:18px;background:rgba(255,255,255,0.15);border-radius:9px;overflow:hidden;margin:14px auto;}}
        .fill{{width:{top1_prob*100:.2f}%;height:100%;background:linear-gradient(90deg,#00f,#00c6ff);}}
        ol{{text-align:left;color:#e9f7ff;}}
        a.btn{{display:inline-block;margin-top:14px;padding:10px 16px;border-radius:8px;background:white;color:#0b3b66;text-decoration:none;font-weight:600;}}
        h2, h3, h4 {{ color: white; }}
      </style>
    </head>
    <body>
      <div class="card">
        <h2>🧠 Prediction Result</h2>
        <img class="preview" src="/uploads/{filename}" alt="Retinal image preview">
        <h3 style="margin-top:10px">{top3[0][0]} — {(top3[0][1]*100):.2f}%</h3>
        <div class="bar"><div class="fill"></div></div>
        <div style="text-align:left;margin-top:12px;">
          <h4>Top 3 predictions</h4>
          <ol>
            <li>{top3[0][0]} — {top3[0][1]*100:.2f}%</li>
            <li>{top3[1][0]} — {top3[1][1]*100:.2f}%</li>
            <li>{top3[2][0]} — {top3[2][1]*100:.2f}%</li>
          </ol>
        </div>
        <a href="/" class="btn">🔁 Try Another</a>
      </div>
    </body>
    </html>
    """

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
