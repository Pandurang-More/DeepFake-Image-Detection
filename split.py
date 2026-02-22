import os, random, shutil

# YOUR dataset location (from your screenshot)
source = r"C:\Users\Pandurang\Desktop\archive\test"

# project folders
train = "train"
test = "test"

for cls in ["FAKE","REAL"]:
    os.makedirs(f"{train}/{cls}", exist_ok=True)
    os.makedirs(f"{test}/{cls}", exist_ok=True)

    files = os.listdir(os.path.join(source, cls))
    random.shuffle(files)

    cut = int(len(files)*0.8)

    for f in files[:cut]:
        shutil.copy(os.path.join(source,cls,f), f"{train}/{cls}/{f}")

    for f in files[cut:]:
        shutil.copy(os.path.join(source,cls,f), f"{test}/{cls}/{f}")

print("DONE ✅ Data split finished")