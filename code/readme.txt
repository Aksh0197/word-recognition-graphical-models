Files:
- solve_lab1.py: exact CRF solutions for Q1 and Q2, including decoding, gradients, training, and prediction output generation.
- run_remaining_sections.py: runs the Q3, Q4, and Q5 experiments and saves plots and summaries.
- ref_optimize.py: starter reference file provided with the assignment.

Environment used:
- Python 3.10
- numpy
- scipy
- matplotlib
- opencv-python

Local third-party binaries used for benchmarking:
- ../third_party/liblinear-2.49/train
- ../third_party/liblinear-2.49/predict
- ../third_party/svm_hmm_learn
- ../third_party/svm_hmm_classify

How to run:
1. Activate the virtual environment:
   source ../.venv/bin/activate

2. Generate the exact CRF outputs for Q1 and Q2:
   python solve_lab1.py

3. Run the remaining experiments for Q3, Q4, and Q5:
   python run_remaining_sections.py

Main outputs:
- ../result/decode_output.txt
- ../result/gradient.txt
- ../result/solution.txt
- ../result/prediction.txt
- ../result/plots/*.png
- ../result/remaining_sections_summary.json

Notes:
- The submission-required result files are the four txt files in ../result.
- The report-ready written answers are in ../REPORT_READY_ANSWERS.md.
