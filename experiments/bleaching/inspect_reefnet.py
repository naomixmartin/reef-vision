# from huggingface_hub import hf_hub_download
# from PIL import Image, ImageDraw, ImageFont
# import matplotlib.pyplot as plt
# import pandas as pd
#
# REPO_ID = "TsinghuaCorals/reefnet_species_images"
#
# # load metadata
# metadata_path = hf_hub_download(repo_id=REPO_ID, filename="metadata.parquet", repo_type="dataset")
# df = pd.read_parquet(metadata_path)
#
# # select 10 random sources and one annotation per source
# train = df[df["split"] == "train"].copy()
# sources = train["source"].drop_duplicates().sample(n=10, random_state=42)
#
# samples = pd.concat([
#     train[train["source"] == source].sample(n=1, random_state=42)
#     for source in sources
# ], ignore_index=True)
#
# fig, axes = plt.subplots(2, 5, figsize=(17, 8))
# axes = axes.flatten()
#
# for i, sample in samples.iterrows():
#     filename = f"data/{sample['file_name']}"
#     image_path = hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")
#
#     with Image.open(image_path) as image:
#         image = image.convert("RGB")
#         x, y = int(sample["Column"]), int(sample["Row"])
#
#         # extract point-centered patch
#         patch = image.crop((x - 112, y - 112, x + 112, y + 112))
#
#         # mark the annotation location
#         draw = ImageDraw.Draw(patch)
#         draw.ellipse((108, 108, 116, 116), outline="red", width=2)
#
#         axes[i].imshow(patch)
#         axes[i].set_title(f"{sample['source']}\n{sample['label_taxonomy']}", fontsize=9)
#         axes[i].axis("off")
#
# plt.tight_layout()
# plt.savefig("reefnet_patch_samples.png", dpi=160, bbox_inches="tight")
# plt.show()
#
# print("Downloaded photographs:", len(samples))
# print("Sources represented:", samples["source"].nunique())
#
# sample = samples[samples["source"] == "Micro_challenge"].iloc[0]
#
# image_path = hf_hub_download(
#     repo_id=REPO_ID,
#     filename=f"data/{sample['file_name']}",
#     repo_type="dataset"
# )
#
# with Image.open(image_path) as image:
#     x, y = int(sample["Column"]), int(sample["Row"])
#     width, height = image.size
#
#     print("Image dimensions:", image.size)
#     print("Annotation:", (x, y))
#     print("Crop boundaries:", (x - 112, y - 112, x + 112, y + 112))
#     print("Within image:", 112 <= x <= width - 112 and 112 <= y <= height - 112)


from huggingface_hub import HfApi

api = HfApi()

files = list(api.list_repo_tree(
    repo_id="TsinghuaCorals/reefnet_species_images",
    repo_type="dataset",
    path_in_repo="data/Kahekili"
))

print("Entries found:", len(files))
for file in files[:10]:
    print(file.path)