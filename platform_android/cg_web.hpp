// ============================================================================
//  CYBERGHOST AI -- platform_android/cg_web.hpp
//  Minimal HTTP/1.1 client over POSIX sockets (cleartext http:// only).
//  For https:// URLs the Android app routes through the Java bridge
//  (CgBridge.httpGet) which uses the platform TLS stack.
//  Zero dependencies: sockets + blocking IO.
// ============================================================================
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <strings.h>
#include "../kernel/cg_base.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <netdb.h>
#include <arpa/inet.h>

namespace cg {
namespace web {

struct Response {
    int  status = 0;
    Str  body;
    Str  error;
    bool ok() const { return status >= 200 && status < 300; }
};

struct Url {
    bool https = false;
    Str host;
    Str path;
    int port = 80;
};

static bool parse_url(const char* url, Url* out) {
    const char* p = strstr(url, "://");
    if (!p) return false;
    out->https = (p - url) == 5 && strncmp(url, "https", 5) == 0;
    const char* rest = p + 3;
    const char* slash = strchr(rest, '/');
    Str hostport;
    if (slash) hostport.assign(rest, (usize)(slash - rest));
    else hostport.assign(rest);
    out->path.assign(slash ? slash : "/");
    const char* colon = strchr(hostport.c_str(), ':');
    if (colon) {
        out->host.assign(hostport.c_str(), (usize)(colon - hostport.c_str()));
        out->port = atoi(colon + 1);
    } else {
        out->host.assign(hostport.c_str());
        out->port = out->https ? 443 : 80;
    }
    return !out->host.empty() && out->port > 0;
}

static bool recv_all(int fd, Response* r, usize max_bytes) {
    char buf[16384];
    usize total = 0;
    bool header_done = false;
    usize body_start = 0;
    Str raw;
    while (total < max_bytes) {
        ssize_t n = recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        raw.append(buf, (usize)n);
        total += (usize)n;
        if (!header_done) {
            const char* hdr_end = strstr(raw.c_str(), "\r\n\r\n");
            if (hdr_end) {
                header_done = true;
                body_start = (usize)(hdr_end - raw.c_str()) + 4;
            }
        }
    }
    if (!header_done) { r->error.assign("no http response"); return false; }
    // Status line.
    r->status = 0;
    {
        const char* sp = strstr(raw.c_str(), " ");
        if (sp) r->status = atoi(sp + 1);
    }
    // Redirect target, if any.
    if (r->status >= 300 && r->status < 400) {
        const char* loc = strcasestr(raw.c_str(), "\r\nLocation: ");
        if (loc) {
            loc += 12;
            const char* e = strstr(loc, "\r\n");
            if (e) r->error.assign(loc, (usize)(e - loc));
        }
    }
    r->body.assign(raw.c_str() + body_start, raw.size() - body_start);
    return true;
}

// Blocking GET over cleartext HTTP. `out` receives the body (max ~8 MB).
inline bool http_get(const char* url, Response* r, int timeout_ms = 15000) {
    Url u;
    r->status = 0;
    r->error.clear();
    r->body.clear();
    if (!parse_url(url, &u)) { r->error.assign("bad url"); return false; }
    if (u.https) { r->error.assign("https requires the platform bridge"); return false; }

    char portstr[16];
    snprintf(portstr, sizeof portstr, "%d", u.port);
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    if (getaddrinfo(u.host.c_str(), portstr, &hints, &res) != 0 || !res) {
        r->error.assign("dns failed");
        return false;
    }
    int fd = socket(res->ai_family, res->ai_socktype, 0);
    if (fd < 0) { freeaddrinfo(res); r->error.assign("socket failed"); return false; }
    struct timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        freeaddrinfo(res);
        close(fd);
        r->error.assign("connect failed");
        return false;
    }
    freeaddrinfo(res);

    Str req;
    req.append("GET ");
    req.append(u.path);
    req.append(" HTTP/1.0\r\nHost: ");
    req.append(u.host);
    req.append("\r\nUser-Agent: CYBERGHOST-AI/0.1\r\nAccept: */*\r\n"
               "Connection: close\r\n\r\n");
    if (send(fd, req.c_str(), req.size(), 0) < 0) {
        close(fd);
        r->error.assign("send failed");
        return false;
    }
    bool ok = recv_all(fd, r, 8u << 20);
    close(fd);
    return ok;
}

} // namespace web
} // namespace cg
