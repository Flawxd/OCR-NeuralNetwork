
#define STB_IMAGE_IMPLEMENTATION
#include "data_loader.h"
#include "stb_image.h"

#include "win_dirent.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>

DataSet *dataset_create(int max_samples, int input_dim, int target_dim) {
  DataSet *ds = (DataSet *)malloc(sizeof(DataSet));
  if (!ds)
    return NULL;

  ds->inputs = (double **)malloc(max_samples * sizeof(double *));
  ds->targets = (double **)malloc(max_samples * sizeof(double *));

  if (!ds->inputs || !ds->targets) {
    free(ds->inputs);
    free(ds->targets);
    free(ds);
    return NULL;
  }

  ds->count = 0;
  ds->input_dim = input_dim;
  ds->target_dim = target_dim;

  return ds;
}

void dataset_free(DataSet *ds) {
  if (!ds)
    return;

  for (int i = 0; i < ds->count; i++) {
    free(ds->inputs[i]);
    free(ds->targets[i]);
  }

  free(ds->inputs);
  free(ds->targets);
  free(ds);
}

void dataset_shuffle(DataSet *ds) {
  if (!ds || ds->count <= 1)
    return;

  for (int i = ds->count - 1; i > 0; i--) {
    int j = rand() % (i + 1);

    double *temp_input = ds->inputs[i];
    ds->inputs[i] = ds->inputs[j];
    ds->inputs[j] = temp_input;

    double *temp_target = ds->targets[i];
    ds->targets[i] = ds->targets[j];
    ds->targets[j] = temp_target;
  }
}

int load_image_32x32(const char *filepath, double *output) {
  int width, height, channels;
  unsigned char *img = stbi_load(filepath, &width, &height, &channels, 1);

  if (!img) {
    return -1;
  }

  if (width != 32 || height != 32) {
    stbi_image_free(img);
    return -1;
  }

  for (int i = 0; i < 1024; i++) {
    output[i] = 1.0 - (img[i] / 255.0);
  }

  stbi_image_free(img);
  return 0;
}

void char_to_onehot(char c, double *target) {

  for (int i = 0; i < 26; i++) {
    target[i] = 0.0;
  }

  int idx = -1;
  if (c >= 'A' && c <= 'Z') {
    idx = c - 'A';
  } else if (c >= 'a' && c <= 'z') {
    idx = c - 'a';
  }

  if (idx >= 0 && idx < 26) {
    target[idx] = 1.0;
  }
}

DataSet *load_ocr_dataset(const char *base_dir) {
  DIR *dir_base = opendir(base_dir);
  if (!dir_base) {
    fprintf(stderr, "Error: Cannot open directory '%s'\n", base_dir);
    return NULL;
  }

  const int MAX_IMAGES = 32000;
  const int INPUT_DIM = 1024;
  const int TARGET_DIM = 26;

  DataSet *ds = dataset_create(MAX_IMAGES, INPUT_DIM, TARGET_DIM);
  if (!ds) {
    closedir(dir_base);
    return NULL;
  }

  struct dirent *dir_entry;
  char path_buf[1024];

  while ((dir_entry = readdir(dir_base)) != NULL) {

    if (dir_entry->d_name[0] == '.')
      continue;

    snprintf(path_buf, sizeof(path_buf), "%s/%s", base_dir, dir_entry->d_name);

    DIR *dir_sub = opendir(path_buf);
    if (!dir_sub)
      continue;

    char label_char = dir_entry->d_name[0];
    printf("Loading letter '%c' from %s...\n", label_char, path_buf);

    struct dirent *file_entry;

    while ((file_entry = readdir(dir_sub)) != NULL) {

      if (file_entry->d_name[0] == '.')
        continue;

      if (ds->count >= MAX_IMAGES) {
        fprintf(stderr, "Warning: Reached max image limit (%d)\n", MAX_IMAGES);
        break;
      }

      char file_full_path[2048];
      snprintf(file_full_path, sizeof(file_full_path), "%s/%s", path_buf,
               file_entry->d_name);

      ds->inputs[ds->count] = (double *)malloc(INPUT_DIM * sizeof(double));
      ds->targets[ds->count] = (double *)malloc(TARGET_DIM * sizeof(double));

      if (!ds->inputs[ds->count] || !ds->targets[ds->count]) {
        free(ds->inputs[ds->count]);
        free(ds->targets[ds->count]);
        continue;
      }

      if (load_image_32x32(file_full_path, ds->inputs[ds->count]) == 0) {
        char_to_onehot(label_char, ds->targets[ds->count]);
        ds->count++;
      } else {

        free(ds->inputs[ds->count]);
        free(ds->targets[ds->count]);
      }
    }

    closedir(dir_sub);
  }

  closedir(dir_base);

  printf("Total loaded: %d images.\n", ds->count);
  return ds;
}
