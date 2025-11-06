# Import necessary libraries
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from transformers import AutoTokenizer, AutoModel
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Define the Dataset Class
class FakedditDataset(Dataset):
    def __init__(self, tsv_file, image_dir, tokenizer, transform=None, max_length=128):
        # Read only required columns with explicit dtypes to reduce memory usage
        try:
            # Some TSVs use 'id' instead of 'image_id' -- try to load both if present
            self.data = pd.read_csv(
                tsv_file,
                sep='\t',
                engine='python'
            )
            # normalize column names
            cols = set(self.data.columns)
            if 'clean_title' not in cols or '2_way_label' not in cols:
                raise ValueError('Required columns not found')
            if 'image_id' not in cols and 'id' in cols:
                self.data = self.data.rename(columns={'id': 'image_id'})
            if 'image_id' not in self.data.columns:
                raise ValueError('No image id column (expected image_id or id)')
            # coerce types
            self.data['clean_title'] = self.data['clean_title'].astype(str)
            self.data['2_way_label'] = self.data['2_way_label'].astype('int64')
            self.data['image_id'] = self.data['image_id'].astype(str)
        except Exception as e:
            raise RuntimeError(f"Failed to read TSV file '{tsv_file}': {e}") from e
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = row['clean_title']
        label = row['2_way_label']
        # support datasets that have 'image_id' or 'id' renamed earlier
        image_id = row['image_id'] if 'image_id' in row.index else row.get('id')

        # Process text
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Process image
        image_path = f"{self.image_dir}/{image_id}.jpg"
        try:
            image = Image.open(image_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception:
            # If image is missing/corrupt, return a zero tensor placeholder
            placeholder = Image.new('RGB', (224, 224), color=(0, 0, 0))
            if self.transform:
                image = self.transform(placeholder)
            else:
                image = transforms.ToTensor()(placeholder)

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'image': image,
            'label': torch.tensor(label, dtype=torch.long)
        }

# 7. Make a prediction on a sample from validation set
def predict_sample(model, dataset, index=0):
    model.eval()
    sample = dataset[index]

    with torch.no_grad():
        input_ids = sample['input_ids'].unsqueeze(0).to(device)
        attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
        image = sample['image'].unsqueeze(0).to(device)

        output = model(input_ids, attention_mask, image)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()

    # Get actual label
    actual_label = sample['label'].item()
    actual_text = dataset.data.iloc[index]['clean_title']

    print("Sample Prediction:")
    print(f"Text: {actual_text}")
    print(f"Actual Label: {'Genuine' if actual_label == 0 else 'Misinformation'}")
    print(f"Predicted: {'Genuine' if predicted_class == 0 else 'Misinformation'}")
    print(f"Confidence: {confidence:.2%}")

    return predicted_class, confidence

# 2. Define the Multimodal Model
class MultimodalClassifier(nn.Module):
    def __init__(self, num_classes=2, dropout_prob=0.3):
        super(MultimodalClassifier, self).__init__()

        # Text branch (smaller DistilBERT to reduce memory)
        # DistilBERT hidden size is 768
        try:
            self.bert = AutoModel.from_pretrained('distilbert-base-uncased')
        except Exception as e:
            # Surface a clearer message if model download / loading fails
            raise RuntimeError(f"Failed to load text model: {e}") from e
        self.text_dropout = nn.Dropout(dropout_prob)

        # Image branch (ResNet-18) and expose penultimate features
        # ResNet-18 final feature size after avgpool is 512
        self.resnet = torchvision.models.resnet18(pretrained=True)
        # replace final fc so that forward(self.resnet) returns feature vector
        self.resnet.fc = nn.Identity()
        self.image_dropout = nn.Dropout(dropout_prob)

        # Classifier head: 768 (text) + 512 (image) = 1280
        self.classifier = nn.Sequential(
            nn.Linear(768 + 512, 512),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(512, num_classes)
        )

    def forward(self, input_ids, attention_mask, image):
        # Text features
        text_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state[:, 0, :]  # CLS token
        text_features = self.text_dropout(text_features)
        
        # Image features
        image_features = self.resnet(image)
        image_features = self.image_dropout(image_features)
        
        # Combine features
        combined = torch.cat([text_features, image_features], dim=1)
        
        # Classification
        output = self.classifier(combined)
        return output

# 3. Initialize components
# Use a smaller tokenizer/model to reduce memory usage
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets and dataloaders
train_dataset = FakedditDataset(
    tsv_file='multimodal_train.tsv',
    image_dir='train_images',
    tokenizer=tokenizer,
    transform=transform
)

val_dataset = FakedditDataset(
    tsv_file='multimodal_validate.tsv',
    image_dir='val_images',
    tokenizer=tokenizer,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)

def main():
    # 4. Initialize model, loss function, and optimizer
    model = MultimodalClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

    # 5. Training loop
    num_epochs = 3  # For demonstration; use more epochs for better results
    train_losses = []
    val_accuracies = []

    print("Starting training...")
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')

        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation phase
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                images = batch['image'].to(device)
                labels = batch['label'].to(device)

                outputs = model(input_ids, attention_mask, images)
                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total if total > 0 else 0.0
        val_accuracies.append(accuracy)

        print(f'Epoch {epoch+1} completed:')
        print(f'Training Loss: {avg_train_loss:.4f}')
        print(f'Validation Accuracy: {accuracy:.2f}%')
        print('-' * 50)

    # 6. Plot training progress
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', label='Training Loss')
    plt.title('Training Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, 'g-', label='Validation Accuracy')
    plt.title('Validation Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_progress.png')  # Save for your report
    plt.show()

    # 7. Make a prediction on a sample from validation set
    print("\n" + "="*50)
    print("SAMPLE PREDICTION RESULTS")
    print("="*50)
    predicted, confidence = predict_sample(model, val_dataset, index=5)  # Change index for different samples

    # 8. Save the model for later use
    torch.save(model.state_dict(), 'multimodal_misinformation_model.pth')
    print("\nModel saved as 'multimodal_misinformation_model.pth'")


if __name__ == '__main__':
    main()
