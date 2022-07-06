class CustomDataset(torch.utils.data.Dataset): 
    def __init__(self, images, targets, transform=None):
        self.images = images
        self.targets = targets
        self.transform = transform

    # return total number of data
    def __len__(self): 
        return len(self.images)

    # return the data mapped to the given index (form: PyTorch Tensor)
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        if cuda:
            x = self.images[idx]
            y = self.targets[idx]
        else:
            x = Tensor(self.images[idx])
            #y = Tensor(self.targets[idx])
            y = self.targets[idx]
        if self.transform:
            x = self.transform(x)

        return x, y



"""
===============================================================
Functions - Learning

*   Test with test set
*   Test with local set (=Validation)
*   Collaborative Knowledge distillation (Co-distillation)
*   Intermediate output extracter
===============================================================
"""


# Test func. returns accuracy
def Test(model, test_loader):
    total, correct = 0, 0
    with torch.no_grad():
        for batch, (images, targets) in enumerate(test_loader):
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            '''targets_list.append(targets)'''

            input_size = (len(images),) + img_size

            test_inputs = Variable(images.view(input_size))

            outputs = model(test_inputs)

            '''predictions = torch.max(outputs, 1)[1].cuda()'''
            predictions = torch.max(outputs, 1)[1]
            correct += (predictions == targets).sum()
            total += len(targets)

    accuracy = correct * 100 / total
    return accuracy

def Validation(ext_model, local_dataloader, extract_logits=True):
    loss_j = 0.0
    with torch.no_grad():
        for step, (images, targets) in enumerate(local_dataloader):
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size

            validation_inputs = Variable(images.view(input_size))
            targets = Variable(targets)
            
            outputs = ext_model(validation_inputs)
            loss_step = loss_fn(outputs, targets)
            if cuda:
                loss_step = loss_step.item()
            loss_j += loss_step

            if extract_logits:
                logits_j_step = torch.exp(outputs)
                if step==0:
                    logits_j = logits_j_step
                else:
                    logits_j = torch.cat((logits_j, logits_j_step))
                        
    if extract_logits:
        return loss_j, logits_j
    else:
        return loss_j

def local_update(node, lr, extract_logits=True):
    dataloader, optim, model = node.trainloader, node.optim, node.model
    if lr != opt.lr:
        optim = torch.optim.Adam(model.parameters(), lr=lr)

    # Local update
    for step, (images, targets) in enumerate(dataloader):
        if cuda:
            images, targets = images.cuda(), targets.cuda()
        input_size = (len(images),) + img_size

        train_inputs = Variable(images.view(input_size))
        targets = Variable(targets)
        
        # Forward pass 
        outputs = model(train_inputs)
        loss = loss_fn(outputs, targets)

        if extract_logits:
            logits = torch.exp(outputs)
        
        # Initializing a gradient as 0 so there is no mixing of gradient among the batches
        optim.zero_grad()
        
        # Propagating the error backward
        loss.backward()
        
        # Optimizing the parameters
        optim.step()
        
        node.model, node.optim = model, optim

    if extract_logits:
        return loss.item(), logits
    else:
        return loss.item()

# Co-Distillation
def codistillation(node, w, teachers, params, return_distances=True):
    alpha, temperature = params['alpha'], params['temperature']
    model, optim, dataloader = node.model, node.optim, node.trainloader
    distances = np.zeros(M)

    for step, (images, targets) in enumerate(dataloader):
        if cuda:
            images, targets = images.cuda(), targets.cuda()
        input_size = (len(images),) + img_size

        train_inputs = Variable(images.view(input_size))
        targets = Variable(targets)

        with torch.no_grad():
            # Extract intermediate output from local model
            getmid = MidGetter(model, return_layers={'fc2': 'finallayer'}, keep_output=True)
            z_i, outputs = getmid(train_inputs)
            z_i = z_i['finallayer']

        loss_me = loss_fn(outputs, targets)

        
        for j in teachers:
            other = getattr(env, 'node_%d' %j)
            ext_model = other.model
            # Extract intermediate output from external model
            with torch.no_grad():
                getmid_ext = MidGetter(ext_model, return_layers={'fc2': 'finallayer'}, keep_output=False)
                z_j = getmid_ext(train_inputs)
                z_j = z_j[0]['finallayer']

            #loss_kd = loss_fn(z_i, z_j)
            z_i,  z_j = F.log_softmax(z_i/temperature, dim=1), F.log_softmax(z_j/temperature, dim=1)
            loss_j = Wasserstein_2d(z_i, z_j)
            distances[j] = loss_j

        loss_kd = np.array(distances.dot(w))
        if cuda:
            loss_kd = Tensor(loss_kd)
        
        loss = loss_me * (1-alpha) + alpha * ((temperature**2) * loss_kd / len(teachers))
        loss.requires_grad_()

        optim.zero_grad()
        loss.backward()
        optim.step()

        node.model, node.optim = model, optim

        if return_distances:
            return loss.item(), distances
        else:
            return loss.item()

# Knowledge Distillation: returns intermediate outputs from two models
def midgetter(model, ext_model, dataloader, softmax=False, temperature=None):
    with torch.no_grad():
        for step, (images, targets) in enumerate(dataloader):
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size

            train_inputs = Variable(images.view(input_size))
            targets = Variable(targets)

            # Extract intermediate output from local model
            getmid = MidGetter(model, return_layers={'fc2': 'finallayer'}, keep_output=False)
            z_i_step = getmid(train_inputs)
            z_i_step = z_i_step[0]['finallayer']
            
            # Extract intermediate output from external model
            getmid_ext = MidGetter(ext_model, return_layers={'fc2': 'finallayer'}, keep_output=False)
            z_j_step = getmid_ext(train_inputs)
            z_j_step = z_j_step[0]['finallayer']

            if step==0:
                z_i, z_j = z_i_step, z_j_step
            else:
                z_i, z_j = torch.cat((z_i, z_i_step)), torch.cat((z_j, z_j_step))
        
    if softmax:
        z_i, z_j = F.softmax(z_i/temperature, dim=1), F.softmax(z_j/temperature, dim=1)
    
    return z_i, z_j



"""
========================
Neural nets
========================
"""
      
class FashionCNN_simple(nn.Module):
    def __init__(self):
        super(FashionCNN_simple, self).__init__()
        
        self.layer1 = nn.Sequential( 
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            #nn.MaxPool2d(2)
        )
        
        self.fc1 = nn.Linear(in_features=128*7*7, out_features=100)
        self.drop = nn.Dropout(0.25)
        self.fc2 = nn.Linear(in_features=100, out_features=10)
        
    def forward(self, x):
        out = self.layer1(x)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.drop(out)
        out = self.fc2(out)
        
        out = F.log_softmax(out, dim=1)
        # added to make the output be prob. dist. (if perform exp(out))
        
        return out

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.MaxPool2d(2)
        )
        self.drop1 = nn.Dropout(0.25)
        self.drop2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128*3*3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.layer1(x)
        x = self.drop1(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        z = self.fc2(x)
        out = F.log_softmax(z, dim=1)
        return out


neural_net = {
    'mnist': Net,
    'fashionmnist': FashionCNN_simple
}

loss_fn = nn.CrossEntropyLoss()
