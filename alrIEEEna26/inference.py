import torch

def predict(model: torch.nn.Module, image: torch.Tensor, device: torch.device):
    model.eval()
    image = image.to(device)
    with torch.no_grad():
        output = model(image)
        predicted_label = torch.argmax(output, dim=1).item()
        
    return predicted_label