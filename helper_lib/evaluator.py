import torch

def evaluate_model(model, data_loader, criterion, device='cpu'):
    """
    Evaluate a trained PyTorch model on a given dataset.

    Args:
        model: The trained model to evaluate.
        data_loader: DataLoader for the validation/test dataset.
        criterion: Loss function used (e.g., nn.CrossEntropyLoss()).
        device: 'cpu' or 'cuda'.

    Returns:
        avg_loss (float): Average loss over the dataset.
        accuracy (float): Classification accuracy in percentage.
    """
    model.to(device)
    model.eval()  # Set model to evaluation mode
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # Disable gradient calculation
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

    avg_loss = total_loss / len(data_loader)
    accuracy = 100 * correct / total

    print(f"Evaluation — Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
    return avg_loss, accuracy
