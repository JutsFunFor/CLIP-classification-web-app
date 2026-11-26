# A workbench for fine-tuning CLIP

Train CLIP on labeled product photos, then try the saved model on an image in the web app. The example dataset groups home appliances by brand.

![Product-image classification in the web app](https://github.com/user-attachments/assets/3750faa9-c2f5-4350-959a-3ddeae5c15f4)

## Run the example

1. Clone the repository and unpack the [example dataset](https://drive.google.com/file/d/1X5EgL_B0oq74XNMpTYmOBjPkQreGmm8B/view?usp=sharing) under `shared/final_aug_dataset/`. It should contain the class folders and `annotations.csv`.
2. From the repository root, build the two images. The supplied Compose configuration requests an NVIDIA GPU for training and inference.

   ```sh
   docker build -t clip-training:latest ./training
   docker build -t clip-inference:latest ./web_app
   docker compose up -d
   ```

3. Once the trained weights are available, open the [classification app](http://localhost:8502). Training and inference logs feed into [Kibana](http://localhost:5601/app/dashboards).

## Follow a training run

| Location | What you’ll find |
| --- | --- |
| [Training configuration](training/config_docker.yaml) | Batch size, epochs, patience and the paths used inside the container |
| `shared/registry/` | Dataset metadata and saved indices for the 70/15/15 train, validation and test split |
| `shared/model_registry/` | Fine-tuned model weights |
| `shared/runs/` | TensorBoard logs. Run `tensorboard --logdir shared/runs` from the repository root. |

![How the training, inference and logging services connect](https://github.com/user-attachments/assets/7964c4f9-4e53-4ff8-af21-b19ea6f05b2d)
