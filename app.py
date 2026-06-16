# 1. התקנת ספריית huggingface_hub
!pip install huggingface_hub

from huggingface_hub import login, HfApi
from fastai.vision.all import *

# 2. התחברות (יפתח חלונית לבקשת טוקן - תייצר טוקן ב-Hugging Face תחת Settings -> Access Tokens)
login() 

# 3. טעינה מחדש של המודל מהדרייב שלך
learn = load_learner('/content/drive/MyDrive/weizmann/GraduationProject/model/fastai_classification_model_galaxies_dan_v4.7.pkl')

# 4. יצוא נקי לתיקייה מקומית
learn.export('model.pkl')

# 5. העלאה ישירה ל-Hugging Face
api = HfApi()
api.upload_file(
    path_or_fileobj="model.pkl",
    path_in_repo="model.pkl",
    repo_id="itamar123454/galaxy1234", # תעדכן את השם אם הוא שונה
    repo_type="model"
)
print("הקובץ הועלה בהצלחה!")