# VisionAI – AI-Based Object Detection System

## 1. Project Overview

VisionAI is an AI-based image processing and object detection web application developed using Python and Flask. The system uses Artificial Intelligence, Machine Learning, and Computer Vision techniques to analyse images and identify objects.

It provides users with features such as object detection, corner detection, and various image processing operations through a user-friendly web interface.

The main aim of this project is to demonstrate how AI and Computer Vision can be used to extract meaningful information from digital images.

## 2. Objectives

- To develop an AI-based object detection system.
- To identify and locate objects in uploaded images.
- To implement corner detection using Computer Vision techniques.
- To perform image processing operations.
- To display detected objects and processed images through a web interface.
- To understand practical applications of AI, Machine Learning, and Computer Vision.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Flask | Web application framework |
| OpenCV | Image processing and corner detection |
| YOLO | AI-based object detection |
| HTML | Webpage structure |
| CSS | Website styling |
| JavaScript | Frontend functionality |
| MySQL  | Database management |

## 4. Main Features

### 1. Object Detection
- Upload an image.
- Detect objects using an AI-based detection model.
- Display bounding boxes around detected objects.
- Show object labels and confidence scores.

### 2. Corner Detection
- Detect important corners and feature points in images.
- Apply Computer Vision techniques.
- Display the processed image.

### 3. Image Processing
The system supports different image processing operations:

- Grayscale Conversion
- Gaussian Blur
- Edge Detection
- Image Sharpening
- Thresholding

### 4. Dashboard
- Provides access to different project modules.
- Displays available image processing and detection features.

### 5. History
- Provides access to previous detection or processing records, if history storage is configured.

### 6. Analytics
- Provides a visual overview of available detection and processing information.

## 5. Project Architecture

The project follows a Flask-based web application architecture.

**Frontend:** HTML, CSS and JavaScript

**Backend:** Python and Flask

**Computer Vision:** OpenCV

**Object Detection:** YOLO-based AI model

**Database:** MySQL (if configured)

## 6. Project Workflow

1. Open the VisionAI web application.
2. Navigate to the dashboard.
3. Select Object Detection or Corner Detection.
4. Upload an image.
5. The backend processes the uploaded image.
6. The AI model or Computer Vision algorithm performs the selected operation.
7. The processed image is generated.
8. The result is displayed on the website.

## 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd VisionAI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open in Browser

```text
http://127.0.0.1:5000/
```

## 8. Project Structure

```text
VisionAI/
│
├── app.py
├── requirements.txt
│
├── static/
│   ├── uploads/
│   ├── results/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│   ├── index.html
│   ├── dashboard.html
│   ├── detect.html
│   ├── corner.html
│   ├── history.html
│   ├── analytics.html
│   └── about.html
│
├── models/
│
└── README.md
```

*Note: The structure above is illustrative. Adjust folder and file names according to your actual repository.*

## 9. Applications

- Security and surveillance systems
- Traffic monitoring
- Industrial automation
- Medical image analysis
- Smart city applications
- Robotics and autonomous systems

## 10. Future Enhancements

- Real-time object detection using video.
- Multiple AI model integration.
- Improved detection accuracy.
- Object tracking.
- Advanced image analysis.
- Exporting detection reports.

## 11. Advantages

- Easy-to-use web interface.
- AI-based object recognition.
- Automated image analysis.
- Multiple Computer Vision operations.
- Fast image processing.

## 12. Conclusion

VisionAI demonstrates the practical implementation of Artificial Intelligence and Computer Vision through a web-based application. It combines object detection, corner detection, and image processing techniques to analyse digital images and provide meaningful visual results.

## 13. Author

Developed as an Academic Project

Project Name: VisionAI – AI-Based Object Detection System

Domain:Artificial Intelligence and Computer Vision

Programming Language: Python

Framework: Flask

---

⭐ If you find this project useful, consider giving the repository a star!
