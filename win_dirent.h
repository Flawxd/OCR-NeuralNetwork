#ifndef WIN_DIRENT_H
#define WIN_DIRENT_H

#ifdef _WIN32
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <windows.h>

struct dirent {
  char d_name[MAX_PATH];
};

typedef struct {
  HANDLE hFind;
  WIN32_FIND_DATA findData;
  struct dirent entry;
  int first;
} DIR;

static DIR *opendir(const char *name) {
  DIR *dir = (DIR *)malloc(sizeof(DIR));
  char search_path[MAX_PATH];
  snprintf(search_path, MAX_PATH, "%s/*", name);
  dir->hFind = FindFirstFile(search_path, &dir->findData);
  if (dir->hFind == INVALID_HANDLE_VALUE) {
    free(dir);
    return NULL;
  }
  dir->first = 1;
  return dir;
}

static struct dirent *readdir(DIR *dir) {
  if (dir->first) {
    dir->first = 0;
  } else {
    if (!FindNextFile(dir->hFind, &dir->findData)) {
      return NULL;
    }
  }
  strncpy(dir->entry.d_name, dir->findData.cFileName, MAX_PATH);
  return &dir->entry;
}

static int closedir(DIR *dir) {
  FindClose(dir->hFind);
  free(dir);
  return 0;
}

#else
#include <dirent.h>
#endif

#endif
