import time
from roboflow import Roboflow

rf = Roboflow(api_key="z6RgFe7TZCTl1OHMciL4")

datasets = [
    ("siabar", "ppe-dataset-for-workplace-safety"),
    ("ufpb-7sswq", "hat-cap-detector"),
    ("data-labelling", "baseballcap"),
    ("lennar-computer-vision-platform", "workplace-safety-and-ppe-detection"),
    ("zaki-chowdhury-ktnqv", "workplace-safety-ditection-using-computer-vision"),
    ("bangga", "ppe-0.3"),
    ("october-person-2-wwcbo", "person-person-person-9vbak")
]

for workspace, project_name in datasets:
    print(f"\n   -  {workspace}/{project_name}")

    project = rf.workspace(workspace).project(project_name)

    versions = project.versions()
    if not versions:
        print("   ⚠️ У проекта нет доступных версий, пропуск")
        continue
    latest = versions[-1]

    print(f"   -  Найдена версия: {latest.version}")
    latest.download("yolov8")
    # time.sleep(30)
