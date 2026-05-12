import subprocess
import time
import os

REST_SECONDS = 3600 
FOLDERS_BEFORE_REST = 7
cnt = 0

for i in range(97, 98):
    folder_str = f"{i:02d}" 
    
    print(f"\n{'='*50}")
    print(f"Starting training on folder {folder_str}")
    print(f"{'='*50}\n")
    
    subprocess.run(["python", "train.py", folder_str])
    
    print(f"\nFolder {folder_str} completed successfully!")
    
    if cnt % FOLDERS_BEFORE_REST == 0 and i != 97 and cnt > 0:
        print("VRAM is cleared.\n")
        
        for remaining in range(REST_SECONDS, 0, -60):
            print(f"Resuming in {remaining // 60} minutes...")
            time.sleep(60)
    cnt += 1

print("\nALL FOLDERS COMPLETED!")