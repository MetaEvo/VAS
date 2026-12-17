import torch
import matplotlib.pyplot as plt
import math

def draw_image_field(data,raw_problem_size, image_size=224, apply_coords_transform=True):
    raw_problem_size = torch.Tensor([raw_problem_size])
    batch_size, problem_size = data.size(0), data.size(1)
    objects = data[:,:,:2]
    if apply_coords_transform: objects, raw_problem_size = coords_transform(objects, raw_problem_size)
    max_dist_factor = image_size
    min_dist_factor = raw_problem_size**0.5 # 14 is the patch count
    is_cvrp = not data.size(-1) == 2
    if is_cvrp:
        demands = data[:,:,2]

    # 创建一个空的矢量场和图像
    demand_field = torch.zeros(batch_size, image_size, image_size)

    # 创建坐标网格
    grid_coords = get_grid_coord(batch_size, image_size)
    for i in range(problem_size):
        grid2obj_vector = objects[:,i].view(batch_size, 1, 1, 2) - grid_coords #shape: batch_size, image_size, image_size, 2
        dist = torch.norm(grid2obj_vector, dim=-1, keepdim=True) # shape: batch_size, image_size, image_size, 1

        dist_inv = torch.clamp(dist.clamp_min(1e-6).reciprocal(), 0, max_dist_factor)
        dist_inv[dist_inv<min_dist_factor[:,None,None,None].expand_as(dist_inv)] = 0
        if is_cvrp:
            demand_field += demands[:,i][:,None,None] * dist_inv.squeeze(-1)
        else:
            demand_field = demand_field + dist_inv.squeeze(-1)
    images = torch.cat((grid_coords, demand_field.unsqueeze(-1)), -1)
    # image_mask = torch.where(demand_field>0, torch.ones_like(demand_field), torch.zeros_like(demand_field))
    # images = images*image_mask.unsqueeze(-1).repeat(1,1,1,3)
    return images

def get_grid_coord(batch_size, image_size):
    start, end = 1 / image_size / 2, 1 - 1 / image_size / 2
    x = torch.linspace(start, end, image_size).view(-1, 1).repeat(1, image_size)
    y = torch.linspace(start, end, image_size).repeat(image_size, 1)
    grid_coords = torch.stack((x, y), 2).view(1, image_size, image_size, 2).repeat(batch_size, 1, 1, 1)
    return grid_coords

def coords_transform(coords, raw_problem_size):
    batch_size = coords.size(0)
    random_variable = torch.rand(batch_size)
    min_size, max_size = 4, 2e3
    refactor_size = max_size**random_variable * min_size**(1-random_variable)
    refactor_size = torch.clamp(refactor_size, raw_problem_size, raw_problem_size*torch.log(raw_problem_size))
    factor = (raw_problem_size/refactor_size).sqrt()[:,None,None]
    coords = coords*factor + torch.rand(batch_size, 2)[:,None,:]*(1-factor)
    return coords, refactor_size


if __name__ == '__main__':
    # 测试draw_image_field函数
    batch_size = 1
    problem_size = 100
    data = torch.rand(batch_size, problem_size, 2)
    # demands = torch.randint(1, 10, (batch_size, problem_size))
    raw_images = draw_image_field(data, problem_size,apply_coords_transform=True)
    images = raw_images/raw_images.abs().amax([1,2],keepdim=True)/2+0.5
    # if images.size(-1) != 3: images = torch.cat((images,torch.zeros(batch_size, images.size(1), images.size(2), 1)), -1)
    plt.imshow(images[0].numpy())
    plt.show()
