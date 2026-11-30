# What combination of factors causes the most stress among students?
CSC 381/576 - Team 2

We decided not to use any of our team members' datasets, and instead figured out a different dataset we wanted to use instead. 


## Data
Our data is from Kaggle:
https://www.kaggle.com/datasets/mdsultanulislamovi/student-stress-monitoring-datasets?select=StressLevelDataset.csv

There were two datasets in the zip folder. We used the dataset StressLevelDataset. We didn't use both datasets since the second dataset described a completely different set of surveyed students, had questions that were somewhat similar but still fairly different, and had a uniform scale across all values as opposed to what StressLevelDataset had.
One row is a result of a full survey for each student. 


## Setup
```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

## Running the Program

```bash
# Open the notebook
jupyter notebook main.ipynb
```

## Who did what
William Burket: Set up initial project folder and parts of files (such as README and powerpoint), used sqlite3 to prepare intial data, did intro to the topic and the question.

Michael Gubler: Built random forest script. Created random forest model and showcase results and figures to indicate model's effectivness.

Alex Meehan: Build SVM model

Sebastian Tran: Built decision tree model.