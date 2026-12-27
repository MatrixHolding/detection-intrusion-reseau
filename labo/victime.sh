#!/bin/sh
# Un site et un accès SSH réglés comme ceux d'un serveur de 2017 : PAM attend environ 2 s après un mot de
# passe faux, sshd ne bannit pas la source après quelques échecs, le site attend 300 s un en-tête incomplet.
nginx
exec /usr/sbin/sshd.pam -D -e -o UsePAM=yes -o PasswordAuthentication=yes -o KbdInteractiveAuthentication=no \
  -o MaxStartups=100:30:200 -o PerSourcePenalties=no
