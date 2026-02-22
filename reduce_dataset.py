import os, random

def limit(folder, keep):
    files = os.listdir(folder)
    random.shuffle(files)

    for f in files[keep:]:
        os.remove(os.path.join(folder,f))

# reduce training set
limit("train/REAL",1000)
limit("train/FAKE",1000)

# reduce test set
limit("test/REAL",200)
limit("test/FAKE",200)

print("DONE ✅ dataset reduced safely")