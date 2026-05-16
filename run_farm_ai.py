import sys
import os

print("\n" + "="*60)
print("🐄 STARTING FARMAI MULTI-MODAL PIPELINE 🐄")
print("="*60)

# Step 1: Run the Analyzer (Vision AI + Thermal Math)
print("\n[STEP 1/2]: Analyzing Images (Roboflow Vision + Thermal Math)...")
# Run analyzer.py as a module so it finds the src package correctly
os.environ["PYTHONPATH"] = "."
exit_code = os.system("python3 src/analyzer.py")

if exit_code != 0:
    print("\n❌ Error during Vision/Thermal analysis. Exiting.")
    sys.exit(1)

# Step 2: Run the Gemini LLM (Anomaly Detection)
print("\n[STEP 2/2]: Sending Data to AI Veterinarian (Gemini LLM)...")
exit_code = os.system("python3 src/gemini_detector.py")

if exit_code != 0:
    print("\n❌ Error during Gemini analysis. Exiting.")
    sys.exit(1)

print("\n" + "="*60)
print("✅ FARMAI PIPELINE COMPLETE ✅")
print("="*60)
