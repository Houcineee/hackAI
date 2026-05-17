# FarmAi: Multi-Modal Cow Health & Behavior Monitoring

FarmAi is an advanced precision livestock monitoring system that combines Computer Vision, Thermal Analytics, and Large Language Models (LLMs) to detect early signs of illness in dairy cows.

## 🚀 Architecture Overview

The system operates as a three-tier pipeline that transforms raw sensor data into actionable veterinary insights.

```mermaid
graph TD
    subgraph Tier 1: Data Ingestion
        A[timestamp.xlsx] --> D[Data Loader]
        B[RGB Images .jpg] --> D
        C[Raw Temp Matrices .npy] --> D
    end

    subgraph Tier 2: AI Feature Extraction
        D -->|RGB| E[Roboflow Vision API]
        E -->|BBox & Class| F[Behavior Engine]
        D -->|Thermal| G[Thermal Engine]
        E -.->|BBox| G
        F --> I[farm_ai_full_results.csv]
        G --> I
    end

    subgraph Tier 3: Expert Diagnosis
        I --> J[Gemini AI Veterinarian]
        J --> L[Final Health Report]
    end
```

## 📊 Key Metrics Tracked
*   **Posture Classification:** Real-time detection of Standing, Walking, or Lying states.
*   **Body Size Index:** Monitors for physical bloating or sudden weight loss via pixel-area analysis.
*   **Activity Level:** Tracks postural transition frequency to detect lethargy or restlessness.
*   **Thermal Analytics:** Maps vision detections to raw sensor data to extract average body temperature and identify inflammatory hotspots.

## 🖼️ Sample Data (Multi-Modal)

| Raw Modality (Input) | RGB Modality (Vision) | Thermal Modality (Temperature) |
| :---: | :---: | :---: |
| ![Raw Sample](assets/sample_raw.jpg) | ![RGB Sample](assets/sample_rgb.jpg) | ![Thermal Sample](assets/sample_thermal.jpg) |
| *Original Camera Feed* | *Preprocessed for Posture* | *Used for Heat Mapping* |

## 🛠️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd FarmAi
   ```

2. **Install Dependencies:**
   ```bash
   pip install pandas numpy opencv-python roboflow google-genai python-dotenv openpyxl
   
```

3. **Configure API Keys:**
   Copy the example environment file and add your keys:
   ```bash
   cp .env.example .env
   # Edit .env with your Roboflow and Gemini API keys
   
```

## 🏃 Running the Pipeline

To run the complete analysis from image scanning to the final AI medical report, execute:

```bash
python3 run_farm_ai.py
```

## 📁 Project Structure
*   `src/data_loader.py`: Synchronizes multimodal data from local folders.
*   `src/analyzer.py`: Integrates Roboflow and Thermal logic.
*   `src/gemini_detector.py`: Generates the expert diagnosis using Gemini 1.5.
*   `run_farm_ai.py`: The master execution script.

## 📚 Resources

*   **Core Dataset:** [Multimodal Dairy Cow Dataset](https://dataverse.nl/file.xhtml?fileId=552213&version=2.0&toolType=PREVIEW)
*   **Google Colab:** [Segmentation & Contouring Notebook](https://colab.research.google.com/drive/1_HtZkYLsniGOqYARVKUTIidG_gk0_8cz?usp=sharing)
*   **Research & Reference Materials:**
    *   [Death Loss PDF](resources/death_loss.pdf)
    *   [High Performance Automated Detection of Sheep PDF](resources/high_performance_automated_detection_of_sheep.pdf)
