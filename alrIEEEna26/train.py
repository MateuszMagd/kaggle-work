import torch

def train(model: torch.nn.Module,
          dataloader: torch.utils.data.DataLoader[tuple[torch.Tensor, torch.Tensor]],
          criterion: torch.nn.Module,
          optimizer: torch.optim.Optimizer,
          device: torch.device):
    model.train()
    
    total_loss = 0.0
        
    for i, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        loss = criterion(outputs, labels)
        
        loss.backward()
        
        optimizer.step()
        
        total_loss += loss.item()
        
        if (i + 1) % 10 == 0:
            print(f"Batch {i + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")
        
    avg_loss = total_loss / len(dataloader)
    torch.save(model.state_dict(), "model.pth")
    return avg_loss


def validate(model: torch.nn.Module,
             dataloader: torch.utils.data.DataLoader[tuple[torch.Tensor, torch.Tensor]],
             criterion: torch.nn.Module,
             device: torch.device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy