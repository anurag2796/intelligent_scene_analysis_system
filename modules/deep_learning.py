"""
Module 11: Deep Learning Integration
Topics: PyTorch for Computer Vision Tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms, models
import cv2
import numpy as np

class DeepLearningCV:
    def __init__(self, device=None):
        if device is None:
            self.device = torch.device('mps' if torch.backends.mps.is_available()
                                      else 'cuda' if torch.cuda.is_available()
                                      else 'cpu')
        else:
            self.device = device

        print(f"Using device: {self.device}")

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def load_pretrained_resnet(self, num_classes=1000):
        """Load pretrained ResNet-50 model"""
        model = models.resnet50(pretrained=True)

        if num_classes != 1000:
            # Replace final layer for custom classes
            model.fc = nn.Linear(model.fc.in_features, num_classes)

        model = model.to(self.device)
        model.eval()

        return model

    def load_pretrained_vgg(self):
        """Load pretrained VGG-16 model"""
        model = models.vgg16(pretrained=True)
        model = model.to(self.device)
        model.eval()

        return model

    def classify_image(self, model, image, top_k=5):
        """
        Classify image using pretrained model
        Returns: top-k predictions with probabilities
        """
        # Preprocess
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)

        # Get top-k predictions
        top_prob, top_indices = torch.topk(probabilities, top_k)

        results = []
        for i in range(top_k):
            results.append({
                'class_idx': top_indices[0][i].item(),
                'probability': top_prob[0][i].item()
            })

        return results

    def segment_image_deeplab(self, image):
        """
        Semantic segmentation using DeepLabV3
        Returns: segmentation mask
        """
        model = models.segmentation.deeplabv3_resnet50(pretrained=True)
        model = model.to(self.device)
        model.eval()

        # Preprocess
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            output = model(input_tensor)['out'][0]

        output_predictions = output.argmax(0).byte().cpu().numpy()

        return output_predictions

    def detect_objects_faster_rcnn(self, image, conf_threshold=0.5):
        """
        Object detection using Faster R-CNN
        Returns: boxes, labels, scores
        """
        model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        model = model.to(self.device)
        model.eval()

        # Preprocess
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        transform = transforms.Compose([transforms.ToTensor()])
        input_tensor = transform(image).to(self.device)

        # Inference
        with torch.no_grad():
            predictions = model([input_tensor])[0]

        # Filter by confidence
        mask = predictions['scores'] > conf_threshold
        boxes = predictions['boxes'][mask].cpu().numpy()
        labels = predictions['labels'][mask].cpu().numpy()
        scores = predictions['scores'][mask].cpu().numpy()

        return boxes, labels, scores

    def extract_features_cnn(self, model, image, layer_name='avgpool'):
        """
        Extract feature vector from intermediate CNN layer
        Returns: feature vector
        """
        features = []

        def hook_fn(module, input, output):
            features.append(output)

        # Register hook
        for name, layer in model.named_modules():
            if name == layer_name:
                layer.register_forward_hook(hook_fn)

        # Preprocess and forward
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _ = model(input_tensor)

        feature_vector = features[0].squeeze().cpu().numpy()

        return feature_vector

    def fine_tune_model(self, base_model, train_loader, num_epochs=10, lr=0.001):
        """
        Fine-tune pretrained model on custom dataset
        train_loader: PyTorch DataLoader
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(base_model.parameters(), lr=lr)

        base_model.train()

        for epoch in range(num_epochs):
            running_loss = 0.0

            for inputs, labels in train_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()

                outputs = base_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            epoch_loss = running_loss / len(train_loader)
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}')

        return base_model

# Simple CNN for custom tasks
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)

        return x

if __name__ == "__main__":
    # Example usage
    dl_cv = DeepLearningCV()
    print("DeepLearningCV module ready")
