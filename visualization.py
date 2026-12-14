import os
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def plot_class_distribution(dataset_path, image_extension='.png'):
    class_counts = {}

    for genre in os.listdir(dataset_path):
        genre_path = os.path.join(dataset_path, genre)
        if os.path.isdir(genre_path):
            count = len([f for f in os.listdir(genre_path) if f.endswith(image_extension)])
            class_counts[genre] = count

    # Bar Chart
    genres = list(class_counts.keys())
    counts = list(class_counts.values())

    plt.figure(figsize=(10, 6))
    plt.bar(genres, counts, color='skyblue')
    plt.xlabel('Genre')
    plt.ylabel('Number of Spectrogram Images')
    plt.title('Number of Spectrograms per Genre')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    total = sum(counts)
    print(f"Total spectrogram images: {total}")

def plot_random_spectrogram_images(dataset_path, num_samples=5, image_extension='.png'):
    all_images = []

    for genre in os.listdir(dataset_path):
        genre_path = os.path.join(dataset_path, genre)
        if os.path.isdir(genre_path):
            for file in os.listdir(genre_path):
                if file.endswith(image_extension):
                    all_images.append(os.path.join(genre_path, file))

    selected_images = random.sample(all_images, num_samples)

    plt.figure(figsize=(15, 3 * num_samples))
    for i, img_path in enumerate(selected_images):
        img = mpimg.imread(img_path)
        plt.subplot(num_samples, 1, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Spectrogram Image: {os.path.basename(img_path)}")

    plt.tight_layout()
    plt.show()

# Example usage
dataset_path = r'D:\genre_final\genre_final\Dataset\images_original'
plot_class_distribution(dataset_path)
plot_random_spectrogram_images(dataset_path, num_samples=5)
